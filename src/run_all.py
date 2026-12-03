# -*- coding: utf-8 -*-
"""总入口（D 实现）。规则见手册 4.5、5.2、6、7.2、7.3。

用法
----
    python -m src.run_all --stage check     # 数据契约核查
    python -m src.run_all --stage dev       # 核查 + 汇总各模型 val 预测 + PCA6 + 校准（val）
    python -m src.run_all --stage freeze    # 由已提交的 val 预测与选参记录生成 configs/frozen.json
    python -m src.run_all --stage refit     # 按冻结方案在 train+val 重拟合
    python -m src.run_all --stage evaluate --allow-test --purpose "正式统一测试"

选参记录（每个模型一份，与预测同目录提交：preds/val/<config>/<model>.json）
-------------------------------------------------------------------------
    config, model          与所在目录、文件名一致
    status                 "ok" 或 "failed"（failed 必须有 reason，且不应有 csv）
    params                 冻结后 refit 使用的参数（JSON 对象）
    feature_source         必须为 "features.py"
    columns_sha256         入选 train 拟合版本的有序列名哈希
    pred_sha256            同目录 <model>.csv 的 SHA-256
    design_sha256          extended / ridge / lasso 必填，三者必须相同
    selection              选参规则与候选清单（建议提供，便于核对预算）

流程守则
--------
- 开发数据只经 ``load_dev``（白名单 CONFIGS × {train, val}）。
- data/restricted 只经 ``open_test``；先写访问意图再读，读后核对 test 身份
  （人数、id→split/group_id、配置成员规则），成败都记日志。
- evaluate 在打开 test 前核验：冻结方案与已提交记录一致、开发数据未变、
  refit 清单身份/代码/方案哈希一致、模型文件在约定目录且哈希一致、模型可加载，
  且“应运行的模块未接入”时直接停止。
- test 文件哈希：冻结时把 data/restricted_test.sha256 的登记值写入方案；evaluate 前登记文件
  不得改动，读 test 时逐字节核对，哈希不符即视为读取失败、整批停止。
- 结果先写入 output/runs/<run_id>/，三配置全部完成后原子切换 output/LATEST_RUN.json 发布。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import getpass
import hashlib
import importlib
import io
import re
import json
import os
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    from . import config
    from . import eval as ev
except ImportError:  # 直接运行 src/run_all.py 时
    import config
    import eval as ev


EXPECTED_COLUMNS = [
    "id", "group_id",
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
    "Month", "OperatingSystems", "Browser", "Region",
    "TrafficType", "VisitorType", "Weekend", "Revenue",
]
NON_FEATURE_COLUMNS = ["id", "group_id", "Revenue"]
DEV_PARTS = ("train", "val")
ALL_MODELS = config.MODELS + config.AUX_MODELS


class DataContractError(RuntimeError):
    """数据文件不满足手册 6.1.1 契约。"""


class FreezeError(RuntimeError):
    """冻结方案、选参记录或 refit 清单不完整、不一致。"""


@dataclass(frozen=True)
class Paths:
    """所有输出/受限路径集中在这里，自检时可整体替换为临时目录。"""
    preds: Path = config.PREDS_DIR
    artifacts: Path = config.ARTIFACTS_DIR
    output: Path = config.OUTPUT_DIR
    restricted: Path = config.RESTRICTED_DIR
    log: Path = config.TEST_ACCESS_LOG
    plan: Path = config.FROZEN_PLAN_PATH
    split: Path = config.SPLIT_PATH
    test_hashes: Path = config.TEST_HASH_PATH
    test_rows: dict = field(default_factory=lambda: dict(config.EXPECTED_TEST_ROWS))
    require_clean_code: bool = True


DEFAULT_PATHS = Paths()


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def columns_sha(columns) -> str:
    return sha256_text("\n".join(map(str, columns)))


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.PROJECT_ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=config.PROJECT_ROOT, capture_output=True, text=True,
                               check=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


# 冻结、refit、evaluate 三处的源码哈希必须一致（见 source_sha256）
# 预测写盘格式：17 位有效数字可无损往返还原任意 float64
PRED_FLOAT_FORMAT = "%.17g"


def source_sha256() -> str:
    """对 src/ 下所有参与拟合与评估的 .py 文件（按路径排序）求联合哈希。"""
    src = Path(__file__).resolve().parent
    files = sorted(p for p in src.rglob("*.py")
                   if p.name != "selfcheck.py" and "__pycache__" not in p.parts)
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(src).as_posix().encode("utf-8") + b"\0")
        h.update(f.read_bytes() + b"\0")
    return h.hexdigest()


def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


_HASH_LINE = re.compile(r"([0-9a-f]{64}) [ *](\S+)")


def load_test_hashes(path: Path) -> dict[str, str]:
    """读取 A 登记的 test 哈希；必须恰好覆盖三套配置，每套一行。只读登记文件，不碰 test。"""
    if not path.exists():
        raise FreezeError(f"缺少 test 哈希登记 {path}")
    found: dict[str, str] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        m = _HASH_LINE.fullmatch(line.strip())
        if not m:
            raise FreezeError(f"test 哈希登记第 {n} 行格式不符：{line!r}")
        name = Path(m.group(2)).name
        cfg = name.removeprefix("test_").removesuffix(".csv")
        if name != f"test_{cfg}.csv" or cfg not in config.CONFIGS:
            raise FreezeError(f"test 哈希登记第 {n} 行文件名不符：{m.group(2)}")
        if cfg in found:
            raise FreezeError(f"test 哈希登记中 {cfg} 重复")
        found[cfg] = m.group(1)
    if set(found) != set(config.CONFIGS):
        raise FreezeError(f"test 哈希登记缺少配置：{sorted(set(config.CONFIGS) - set(found))}")
    return found


def labels_to_int(values, where: str) -> np.ndarray:
    """Revenue 只接受布尔或 0/1 整数；其他取值在转换前直接报错。"""
    s = pd.Series(values)
    if s.isna().any():
        raise DataContractError(f"{where}: Revenue 有缺失")
    if s.dtype == bool:
        return s.astype(int).to_numpy()
    if pd.api.types.is_integer_dtype(s) and set(s.unique()) <= {0, 1}:
        return s.astype(int).to_numpy()
    raise DataContractError(f"{where}: Revenue 只能是布尔或 0/1，实际取值 {sorted(map(str, s.unique()))[:5]}")


# ---------------------------------------------------------------------------
# 数据契约（手册 2.2、6.1.1；A↔D 交叉复核中 D 的部分）
# ---------------------------------------------------------------------------

def verify_split_hash(split_path: Path = config.SPLIT_PATH) -> str:
    recorded = config.SPLIT_HASH_PATH.read_text(encoding="utf-8").split()[0].strip().lower()
    actual = sha256_file(split_path)
    if split_path == config.SPLIT_PATH and recorded != actual:
        raise DataContractError(f"split_index.csv 哈希不符：登记 {recorded}，实际 {actual}")
    return actual


def load_split_index(split_path: Path = config.SPLIT_PATH) -> pd.DataFrame:
    split = pd.read_csv(split_path)
    if list(split.columns) != ["id", "group_id", "split"]:
        raise DataContractError(f"split_index 列不符：{list(split.columns)}")
    if len(split) != config.EXPECTED_SPLIT_ROWS:
        raise DataContractError(f"split_index 应有 {config.EXPECTED_SPLIT_ROWS} 行，实际 {len(split)}")
    if not np.array_equal(np.sort(split["id"].to_numpy()), np.arange(config.EXPECTED_SPLIT_ROWS)):
        raise DataContractError("split_index 的 id 不是完整的 0…12329")
    bad = set(split["split"]) - {"train", "val", "test"}
    if bad:
        raise DataContractError(f"split_index 出现未知 split：{bad}")
    first = split.groupby("group_id")["id"].min()
    if (first.index.to_numpy() != first.to_numpy()).any():
        raise DataContractError("group_id 不等于组内最小 id")
    if (split.groupby("group_id")["split"].nunique() > 1).any():
        raise DataContractError("有重复组跨越了不同 split")
    return split


def load_dev(cfg: str, part: str) -> pd.DataFrame:
    """唯一的开发数据读取函数；在任何 I/O 之前做白名单检查。"""
    if cfg not in config.CONFIGS:
        raise ValueError(f"未知配置 {cfg!r}；只允许 {config.CONFIGS}")
    if part not in DEV_PARTS:
        raise ValueError(f"开发阶段只允许 {DEV_PARTS}，拒绝 {part!r}")
    path = config.DEV_DIR / cfg / f"{part}.csv"
    df = pd.read_csv(path)
    if list(df.columns) != EXPECTED_COLUMNS:
        raise DataContractError(f"{cfg}/{part}: 列顺序与契约不符")
    return df


def check_part(cfg: str, part: str, df: pd.DataFrame, split: pd.DataFrame,
               expected_n: int | None = None) -> dict:
    where = f"{cfg}/{part}"
    if list(df.columns) != EXPECTED_COLUMNS:
        raise DataContractError(f"{where}: 列顺序与契约不符")
    if df.isna().any().any():
        raise DataContractError(f"{where}: 存在缺失值")
    if not df["id"].is_unique:
        raise DataContractError(f"{where}: id 不唯一")
    y = labels_to_int(df["Revenue"], where)
    if expected_n is None:
        expected_n = config.EXPECTED_DEV_ROWS[(cfg, part)]
    if len(df) != expected_n:
        raise DataContractError(f"{where}: 应有 {expected_n} 行，实际 {len(df)}")
    m = df[["id", "group_id"]].merge(split, on="id", how="left", suffixes=("", "_split"),
                                     validate="one_to_one")
    if m["split"].isna().any():
        raise DataContractError(f"{where}: {int(m['split'].isna().sum())} 个 id 不在切分表")
    if (m["split"] != part).any():
        raise DataContractError(f"{where}: {int((m['split'] != part).sum())} 行属于其他 split")
    if (m["group_id"] != m["group_id_split"]).any():
        raise DataContractError(f"{where}: group_id 与切分表不一致")
    vt = sorted(df["VisitorType"].unique())
    if ("Other" in vt) != (cfg == "keep_other"):
        raise DataContractError(f"{where}: VisitorType 水平与配置不符 {vt}")
    if cfg != "keep_dup" and (df["id"] != df["group_id"]).any():
        raise DataContractError(f"{where}: 本应每组只保留首行（id = group_id）")
    return {"config": cfg, "part": part, "n": len(df), "n_groups": int(df["group_id"].nunique()),
            "dup_extra_rows": int(len(df) - df["group_id"].nunique()),
            "purchases": int(y.sum()), "purchase_rate": round(float(y.mean()), 4),
            "visitor_types": "/".join(vt)}


def check_membership(part: str, frames: dict[str, pd.DataFrame], split: pd.DataFrame) -> None:
    """三配置之间的成员关系（不读原始数据，只用切分表与数据文件互证）。"""
    if "keep_dup" in frames:
        dup = frames["keep_dup"]
        members = split[(split["split"] == part) & split["group_id"].isin(dup["group_id"])]["id"]
        if set(members) != set(dup["id"]):
            raise DataContractError(f"keep_dup/{part}: 未包含所属组的全部成员")
        if "main" in frames and set(frames["main"]["id"]) != set(dup.loc[dup["id"] == dup["group_id"], "id"]):
            raise DataContractError(f"main/{part}: 不等于 keep_dup 中各组首行")
    if "keep_other" in frames and "main" in frames:
        other = frames["keep_other"]
        if set(other.loc[other["VisitorType"] != "Other", "id"]) != set(frames["main"]["id"]):
            raise DataContractError(f"keep_other/{part}: 去掉 Other 后不等于 main")


def check_data(configs=None, loader=None, verbose: bool = True) -> pd.DataFrame:
    """数据契约核查。不打开 data/restricted/，也不读原始数据。"""
    configs = list(configs or config.CONFIGS)
    loader = loader or load_dev
    split_hash = verify_split_hash()
    split = load_split_index()
    rows = []
    for part in DEV_PARTS:
        frames = {cfg: loader(cfg, part) for cfg in configs}
        rows += [check_part(cfg, part, df, split) for cfg, df in frames.items()]
        check_membership(part, frames, split)
    for cfg in configs:
        tr, va = set(loader(cfg, "train")["group_id"]), set(loader(cfg, "val")["group_id"])
        if tr & va:
            raise DataContractError(f"{cfg}: train 与 val 共享 {len(tr & va)} 个组")
    table = pd.DataFrame(rows)
    if verbose:
        print(f"[check] split_index 哈希一致（{split_hash[:12]}…），"
              f"{len(split)} 行，{split['group_id'].nunique()} 组")
        print(table.to_string(index=False))
    return table


def check_test_identity(frames: dict[str, pd.DataFrame], split: pd.DataFrame,
                        expected_rows: dict) -> pd.DataFrame:
    """test 身份核验：人数、id→split/group_id、配置成员规则（手册 2.2、6.1.1）。"""
    rows = [check_part(cfg, "test", df, split, expected_rows[cfg]) for cfg, df in frames.items()]
    check_membership("test", frames, split)
    return pd.DataFrame(rows)


def dev_data_hashes(configs) -> dict:
    return {cfg: {part: sha256_file(config.DEV_DIR / cfg / f"{part}.csv") for part in DEV_PARTS}
            for cfg in configs}


# ---------------------------------------------------------------------------
# 校准（手册 4.5）
# ---------------------------------------------------------------------------

def calibration_edges(p: np.ndarray, bins: int = config.CALIBRATION_BINS) -> list[float]:
    """由验证集预测确定十分位内部边界（去重后可能少于 bins−1 个）。"""
    q = np.quantile(np.asarray(p, dtype=float), np.linspace(0, 1, bins + 1)[1:-1])
    return [float(x) for x in np.unique(q)]


def calibration_table(y, p, edges) -> pd.DataFrame:
    """按固定内部边界分档；两端开放，test 落在 val 范围外也能归档。"""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    idx = np.digitize(p, np.asarray(edges, dtype=float), right=True)
    bounds = [-np.inf] + list(edges) + [np.inf]
    rows = []
    for b in range(len(bounds) - 1):
        mask = idx == b
        n = int(mask.sum())
        rows.append({"bin": b + 1, "lower": bounds[b], "upper": bounds[b + 1], "n": n,
                     "mean_pred": float(p[mask].mean()) if n else np.nan,
                     "purchase_rate": float(y[mask].mean()) if n else np.nan})
    return pd.DataFrame(rows)


def save_calibration_plot(tables: dict[str, pd.DataFrame], path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="perfect calibration")
    for model, t in tables.items():
        t = t[t["n"] > 0]
        ax.plot(t["mean_pred"], t["purchase_rate"], marker="o", lw=1.5, label=model)
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed purchase rate")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 选参记录与 dev 汇总
# ---------------------------------------------------------------------------

def read_record(pred_dir: Path, cfg: str, model: str) -> tuple[dict | None, str | None]:
    """读取并核对选参记录；返回 (记录, 问题)。不存在返回 (None, None)。"""
    path = pred_dir / f"{model}.json"
    if not path.exists():
        return None, None
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return None, f"选参记录无法解析：{e}"
    if rec.get("config") != cfg or rec.get("model") != model:
        return rec, f"选参记录身份不符（{rec.get('config')}/{rec.get('model')}）"
    status = rec.get("status")
    if status == "failed":
        if not rec.get("reason"):
            return rec, "失败记录缺少 reason"
        if (pred_dir / f"{model}.csv").exists():
            return rec, "记录为失败却同时提交了预测"
        return rec, None
    if status != "ok":
        return rec, f"status 只能是 ok/failed，实际 {status!r}"
    if rec.get("feature_source") != "features.py":
        return rec, f"选参所用特征为 {rec.get('feature_source')!r}，不是正式 features.py"
    if not isinstance(rec.get("params"), dict):
        return rec, "缺少 params"
    csv = pred_dir / f"{model}.csv"
    if not csv.exists():
        return rec, "记录为 ok 但缺少预测文件"
    if rec.get("pred_sha256") != sha256_file(csv):
        return rec, "预测文件与选参记录的 pred_sha256 不符（可能来自另一轮选参）"
    if model in config.SHARED_MATRIX_MODELS and not rec.get("design_sha256"):
        return rec, "extended/ridge/lasso 必须填写 design_sha256"
    return rec, None


def collect_predictions(cfg: str, pred_dir: Path, expected_ids) -> tuple[dict, dict, pd.DataFrame]:
    """读取 pred_dir 下各模型预测与选参记录；返回 (预测, 记录, 状态表)。

    D 的树模型必须带合格记录才计分；B/C 的模型缺记录时照常计分并提示冻结前补齐。
    """
    preds, records, status = {}, {}, []
    for model in ALL_MODELS:
        rec, problem = read_record(pred_dir, cfg, model)
        csv = pred_dir / f"{model}.csv"
        if problem:
            status.append((model, "拒收", problem))
            continue
        if rec is not None:
            records[model] = rec
            if rec["status"] == "failed":
                status.append((model, "登记失败", rec["reason"]))
                continue
        if not csv.exists():
            status.append((model, "未提交", ""))
            continue
        if rec is None and model in config.D_TREE_MODELS:
            status.append((model, "拒收", "缺少选参记录 preds/val/<config>/<model>.json"))
            continue
        try:
            preds[model] = ev.load_predictions(csv, expected_ids, name=f"{cfg}/{model}")
            status.append((model, "ok", "" if rec else "缺选参记录（冻结前需补）"))
        except ev.PredictionError as e:
            status.append((model, "校验失败", str(e)))
    table = pd.DataFrame(status, columns=["model", "status", "detail"])
    table.insert(1, "role", table["model"].map(ev.model_role))
    return preds, records, table


def consistency_table(ids, preds: dict) -> pd.DataFrame:
    rows = []
    for ref, new in config.CONSISTENCY_CHECKS:
        if ref in preds and new in preds:
            rows.append({"reference": ref, "new": new, **ev.consistency_check(ids, preds[ref], preds[new])})
        else:
            rows.append({"reference": ref, "new": new, "passed": None,
                         "max_abs_diff": np.nan, "at_id": None, "tolerance": config.CONSISTENCY_TOL})
    return pd.DataFrame(rows)


def run_dev(configs=None, paths: Paths = DEFAULT_PATHS, verbose: bool = True) -> dict:
    """开发阶段：核查数据，校验并评分各负责人提交的 val 预测，输出 PCA6 与校准（val）。

    每次运行都先删除上次的汇总文件，保证汇总只反映本次读到的预测。
    """
    configs = list(configs or config.CONFIGS)
    check_data(configs, verbose=verbose)
    summary = {}
    for cfg in configs:
        val = load_dev(cfg, "val")
        y = labels_to_int(val["Revenue"], f"{cfg}/val")
        out = paths.artifacts / cfg
        out.mkdir(parents=True, exist_ok=True)
        for old in list(out.glob("val_*.csv")) + list(out.glob("val_*.png")):
            old.unlink()
        preds, _, status = collect_predictions(cfg, paths.preds / "val" / cfg, val["id"].to_numpy())
        scores = ev.score_table(y, preds)
        scores.insert(0, "stage", "val（train 拟合）")
        scores.to_csv(out / "val_scores.csv", index=False, encoding="utf-8")
        status.to_csv(out / "val_status.csv", index=False, encoding="utf-8")
        cons = consistency_table(val["id"].to_numpy(), preds)
        cons.to_csv(out / "val_consistency.csv", index=False, encoding="utf-8")
        cal = {m: calibration_table(y, preds[m], calibration_edges(preds[m]))
               for m in config.CALIBRATION_MODELS if m in preds}
        for m, t in cal.items():
            t.to_csv(out / f"val_calibration_{m}.csv", index=False, encoding="utf-8")
        if cal:
            save_calibration_plot(cal, out / "val_calibration.png", f"{cfg} validation")
        if verbose:
            print(f"\n[dev] {cfg} 验证集成绩（{len(preds)} 个模型通过校验）：")
            if len(scores):
                print(scores.drop(columns="stage").to_string(
                    index=False, float_format=lambda x: f"{x:.4f}"))
            for r in status[~status["status"].isin(["ok", "未提交"]) | (status["detail"] != "")].itertuples():
                print(f"[dev] {cfg}/{r.model}: {r.status} — {r.detail}")
            todo = status.loc[status["status"] == "未提交", "model"].tolist()
            if todo:
                print(f"[dev] {cfg} 尚未提交：{', '.join(todo)}")
        summary[cfg] = {"scored": sorted(preds),
                        "status": dict(zip(status["model"], status["status"])),
                        "consistency": cons.to_dict(orient="records")}
    (paths.artifacts / "dev_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# 冻结（手册 5.2、7.2）
# ---------------------------------------------------------------------------

def param_grid(model: str) -> list[dict]:
    """手册 5.1 的预定候选参数，由各模型的 refit 模块提供。

    提供 ``grid(model)`` 的模块（树、PCA/收缩）直接使用；B 的无惩罚 Logistic 无搜索，
    唯一允许的参数是模块统一的迭代上限与容差（手册 5.1 末条）。
    """
    module = config.MODEL_REFIT_MODULES.get(model)
    if module is None:
        raise FreezeError(f"{model}: 未登记 refit 模块，无法核验参数")
    mod = importlib.import_module(module)
    if hasattr(mod, "grid"):
        return mod.grid(model)
    if hasattr(mod, "MAXITER") and hasattr(mod, "TOL"):
        return [{"maxiter": mod.MAXITER, "tol": mod.TOL}]
    raise FreezeError(f"{model}: 模块 {module} 未提供预定网格")


def _validate_params(cfg: str, model: str, params: dict) -> None:
    if params not in param_grid(model):
        raise FreezeError(f"{cfg}/{model}: 参数 {params} 不在手册 5.1 的预定网格内")


def run_freeze(configs=None, paths: Paths = DEFAULT_PATHS, verbose: bool = True) -> dict:
    """由已提交的 val 预测与选参记录生成冻结方案；任何缺漏都拒绝冻结。"""
    configs = list(configs or config.CONFIGS)
    check_data(configs, verbose=False)
    plan = {"frozen_at": now(), "code": git_commit(), "source_sha256": source_sha256(),
            "split_sha256": sha256_file(paths.split),
            "dev_data": dev_data_hashes(configs), "configs": {}}
    registered = load_test_hashes(paths.test_hashes)
    plan["test_sha256"] = {cfg: registered[cfg] for cfg in configs}
    problems = []
    for cfg in configs:
        val = load_dev(cfg, "val")
        y = labels_to_int(val["Revenue"], f"{cfg}/val")
        pred_dir = paths.preds / "val" / cfg
        preds, records, status = collect_predictions(cfg, pred_dir, val["id"].to_numpy())
        models = {}
        for r in status.itertuples():
            m = r.model
            if r.status == "登记失败":
                models[m] = {"status": "failed", "reason": records[m]["reason"],
                             "selection_sha256": sha256_file(pred_dir / f"{m}.json")}
            elif r.status == "ok" and m in records:
                rec = records[m]
                try:
                    _validate_params(cfg, m, rec["params"])
                except FreezeError as e:
                    problems.append(str(e))
                models[m] = {"status": "ok", "params": rec["params"],
                             "feature_source": rec["feature_source"],
                             "columns_sha256": rec.get("columns_sha256"),
                             "design_sha256": rec.get("design_sha256"),
                             "pred_sha256": rec["pred_sha256"],
                             "selection_sha256": sha256_file(pred_dir / f"{m}.json")}
            else:
                problems.append(f"{cfg}/{m}: {r.status}{'：' + r.detail if r.detail else ''}")
        ok = {m for m, e in models.items() if e["status"] == "ok"}
        designs = {models[m]["design_sha256"] for m in config.SHARED_MATRIX_MODELS if m in ok}
        if len(designs) > 1:
            problems.append(f"{cfg}: extended/ridge/lasso 的 design_sha256 不一致")
        cons = consistency_table(val["id"].to_numpy(), preds).to_dict(orient="records")
        for c in cons:
            if c["reference"] in ok and c["new"] in ok and not c["passed"]:
                problems.append(f"{cfg}: {c['new']} 对 {c['reference']} 一致性未通过"
                                f"（最大差 {c['max_abs_diff']:.2e} @ id {c['at_id']}）")
        edges = {m: calibration_edges(preds[m]) for m in config.CALIBRATION_MODELS if m in ok}
        plan["configs"][cfg] = {"models": models, "dev_consistency": cons,
                                "calibration_edges": edges}
    if problems:
        raise FreezeError("不能冻结：\n  " + "\n  ".join(problems))
    paths.plan.parent.mkdir(parents=True, exist_ok=True)
    paths.plan.write_text(json.dumps(plan, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    if verbose:
        print(f"[freeze] 已生成 {paths.plan}（方案哈希 {sha256_file(paths.plan)[:12]}…），请全员核对")
    return plan


def load_plan(paths: Paths, configs) -> tuple[dict, str]:
    """读取冻结方案并与当前已提交的记录、预测、数据逐项核对。

    refit 使用的参数必须与已核验的选参记录完全相同；方案里抄写的副本不被单独信任。
    """
    if not paths.plan.exists():
        raise FreezeError(f"缺少冻结方案 {paths.plan}")
    text = paths.plan.read_text(encoding="utf-8")
    plan = json.loads(text)
    if plan.get("split_sha256") != sha256_file(paths.split):
        raise FreezeError("冻结方案记录的切分哈希与当前 split_index.csv 不一致")
    if not plan.get("source_sha256"):
        raise FreezeError("冻结方案缺少源码哈希 source_sha256")
    registered = load_test_hashes(paths.test_hashes)
    for cfg in configs:
        if plan.get("test_sha256", {}).get(cfg) != registered[cfg]:
            raise FreezeError(f"{cfg}: test 哈希登记与冻结时不一致（或冻结方案未记录）")
        spec_cfg = plan.get("configs", {}).get(cfg)
        if spec_cfg is None:
            raise FreezeError(f"冻结方案缺少配置 {cfg}")
        if plan.get("dev_data", {}).get(cfg) != dev_data_hashes([cfg])[cfg]:
            raise FreezeError(f"{cfg}: 开发数据与冻结时不一致")
        models = spec_cfg.get("models", {})
        if set(models) != set(ALL_MODELS):
            raise FreezeError(f"{cfg}: 冻结方案的模型清单不完整或多余："
                              f"缺 {sorted(set(ALL_MODELS) - set(models))}，多 {sorted(set(models) - set(ALL_MODELS))}")
        pred_dir = paths.preds / "val" / cfg
        for m, spec in models.items():
            rec_path = pred_dir / f"{m}.json"
            if not rec_path.exists() or sha256_file(rec_path) != spec.get("selection_sha256"):
                raise FreezeError(f"{cfg}/{m}: 选参记录缺失或与冻结时不一致")
            rec, problem = read_record(pred_dir, cfg, m)
            if problem:
                raise FreezeError(f"{cfg}/{m}: {problem}")
            if spec.get("status") != rec.get("status"):
                raise FreezeError(f"{cfg}/{m}: 冻结状态与选参记录不一致")
            if spec["status"] == "failed":
                continue
            # read_record 已核对 csv 的哈希等于记录中的 pred_sha256
            for key in ("params", "feature_source", "pred_sha256", "columns_sha256", "design_sha256"):
                if spec.get(key) != rec.get(key):
                    raise FreezeError(f"{cfg}/{m}: 冻结方案的 {key} 与已核验的选参记录不一致")
            _validate_params(cfg, m, spec["params"])
        ok = {m for m, s in models.items() if s["status"] == "ok"}
        designs = {models[m].get("design_sha256") for m in config.SHARED_MATRIX_MODELS if m in ok}
        if len(designs) > 1 or None in designs:
            raise FreezeError(f"{cfg}: extended/ridge/lasso 的设计矩阵未登记或不一致")
        cons = spec_cfg.get("dev_consistency")
        if not isinstance(cons, list):
            raise FreezeError(f"{cfg}: 冻结方案缺少开发阶段一致性检查记录")
        for ref, new in config.CONSISTENCY_CHECKS:
            if ref in ok and new in ok:
                hits = [c for c in cons if c.get("reference") == ref and c.get("new") == new]
                if len(hits) != 1 or hits[0].get("passed") is not True:
                    raise FreezeError(f"{cfg}: {new} 对 {ref} 的开发阶段一致性检查缺失或未通过")
        for m in config.CALIBRATION_MODELS:
            if m in ok and m not in spec_cfg.get("calibration_edges", {}):
                raise FreezeError(f"{cfg}: 缺少 {m} 的校准边界")
    return plan, sha256_text(text)


# ---------------------------------------------------------------------------
# refit（手册 5.2）
# ---------------------------------------------------------------------------

def _refit_callable(model: str, registry: dict | None):
    if registry is not None:
        return registry.get(model)
    module = config.MODEL_REFIT_MODULES.get(model)
    return None if module is None else importlib.import_module(module).refit


def model_path(paths: Paths, cfg: str, model: str) -> Path:
    """模型文件只能位于 artifacts/<cfg>/models/<model>.joblib。"""
    if cfg not in config.CONFIGS or model not in ALL_MODELS:
        raise FreezeError(f"非法的配置或模型名：{cfg}/{model}")
    base = (paths.artifacts / cfg / "models").resolve()
    p = (base / f"{model}.joblib").resolve()
    if p.parent != base:
        raise FreezeError(f"{cfg}/{model}: 模型路径越界")
    return p


def _persist_model(fitted, path: Path) -> str:
    """保存模型并返回哈希。任何写盘异常都向上抛出、停止整批，不记为模型失败。"""
    joblib.dump(fitted, path)
    return sha256_file(path)


def run_refit(configs=None, paths: Paths = DEFAULT_PATHS, registry: dict | None = None,
              verbose: bool = True) -> dict:
    """按冻结方案在 train+val 上从头拟合，保存模型与 refit 清单。不读 test。

    - 应运行的模型没有 refit 模块：接入未完成，直接停止；
    - 冻结时已登记失败：记 failed（kind=frozen）；
    - 拟合本身报错：记 failed（kind=refit_error，不可估计）；
    - 保存模型、计算哈希等写盘错误：直接停止，不产出清单；
    - extended/ridge/lasso 重拟合后的最终设计矩阵（对象的 ``design_sha256_``）缺失或不一致：
      直接停止，不产出清单（手册 6.2）。
    """
    configs = list(configs or config.CONFIGS)
    plan, plan_sha = load_plan(paths, configs)
    source = source_sha256()
    if source != plan["source_sha256"]:
        raise FreezeError("当前源码与冻结时不一致（source_sha256），需要重新冻结")
    missing = sorted({m for cfg in configs for m, s in plan["configs"][cfg]["models"].items()
                      if s["status"] == "ok" and _refit_callable(m, registry) is None})
    if missing:
        raise FreezeError(f"以下模型应运行但尚未接入 refit 模块：{missing}（在 config.MODEL_REFIT_MODULES 登记）")
    manifests = {}
    for cfg in configs:
        train_val = pd.concat([load_dev(cfg, "train"), load_dev(cfg, "val")], ignore_index=True)
        model_dir = paths.artifacts / cfg / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        for old in model_dir.glob("*.joblib"):
            old.unlink()
        (paths.artifacts / cfg / "refit_manifest.json").unlink(missing_ok=True)
        entries = {}
        for model, spec in plan["configs"][cfg]["models"].items():
            if spec["status"] == "failed":
                entries[model] = {"status": "failed", "kind": "frozen", "reason": spec["reason"]}
                continue
            try:
                fitted = _refit_callable(model, registry)(cfg, train_val, spec["params"], model)
            except Exception as e:
                entries[model] = {"status": "failed", "kind": "refit_error",
                                  "reason": f"{type(e).__name__}: {e}"}
                continue
            sha = _persist_model(fitted, model_path(paths, cfg, model))
            cols, cols_sha = fitted_columns(cfg, model, fitted)
            entries[model] = {"status": "ok", "sha256": sha, "columns": cols,
                              "columns_sha256": cols_sha,
                              "design_sha256": getattr(fitted, "design_sha256_", None)}
        check_final_design(cfg, entries)
        manifest = {"config": cfg, "plan_sha256": plan_sha, "source_sha256": source,
                    "code": git_commit(), "train_val_rows": len(train_val), "fitted_at": now(),
                    "models": entries}
        (paths.artifacts / cfg / "refit_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        manifests[cfg] = manifest
        if verbose:
            bad = {m: e["reason"] for m, e in entries.items() if e["status"] != "ok"}
            print(f"[refit] {cfg}: 成功 {len(entries) - len(bad)}/{len(entries)}；失败 {bad or '无'}")
    return manifests


def fitted_columns(cfg: str, model: str, fitted) -> tuple[list | None, str | None]:
    """重拟合对象的有序特征列（不含截距）与列哈希，写入 refit 清单供复核。

    树：Pipeline 中 raw 步骤的 ``columns_``；B/C：对象的 ``columns`` 或 ``exog_names``（去掉截距），
    并与对象自报的 ``columns_sha256_`` 核对。
    """
    raw = fitted.named_steps.get("raw") if hasattr(fitted, "named_steps") else None
    if raw is not None and hasattr(raw, "columns_"):
        cols = list(raw.columns_)
    elif getattr(fitted, "columns", None) is not None:
        cols = list(fitted.columns)
    elif getattr(fitted, "exog_names", None) is not None:
        cols = [c for c in fitted.exog_names if c != "Intercept"]
    else:
        cols = None
    own = getattr(fitted, "columns_sha256_", None)
    computed = columns_sha(cols) if cols else None
    if own is not None and computed is not None and own != computed:
        raise FreezeError(f"{cfg}/{model}: 对象自报的 columns_sha256_ 与其列名不符")
    return cols, computed or own


def check_final_design(cfg: str, entries: dict) -> None:
    """同一配置下成功重拟合的 extended/ridge/lasso 必须报告同一个最终设计矩阵哈希。"""
    ok = [m for m in config.SHARED_MATRIX_MODELS if entries.get(m, {}).get("status") == "ok"]
    missing = [m for m in ok if not entries[m].get("design_sha256")]
    if missing:
        raise FreezeError(f"{cfg}: {missing} 重拟合对象缺少 design_sha256_，无法核对最终设计矩阵")
    if len({entries[m]["design_sha256"] for m in ok}) > 1:
        raise FreezeError(f"{cfg}: extended/ridge/lasso 重拟合的最终设计矩阵不一致："
                          + "，".join(f"{m}={entries[m]['design_sha256'][:12]}…" for m in ok))


def verify_refit(paths: Paths, configs) -> tuple[str, dict, dict, dict]:
    """打开 test 之前的全部核验；返回 (方案哈希, 冻结方案, refit 清单, 已加载模型)。"""
    plan, plan_sha = load_plan(paths, configs)
    source = source_sha256()
    if source != plan["source_sha256"]:
        raise FreezeError("当前源码与冻结时不一致（source_sha256）")
    code = git_commit()
    if paths.require_clean_code and (code.endswith("-dirty") or code == "unknown"):
        raise FreezeError(f"正式评估要求干净的代码版本，当前为 {code}")
    manifests, loaded = {}, {}
    for cfg in configs:
        mpath = paths.artifacts / cfg / "refit_manifest.json"
        if not mpath.exists():
            raise FreezeError(f"{cfg}: 缺少 refit 清单，先运行 --stage refit")
        man = json.loads(mpath.read_text(encoding="utf-8"))
        if man.get("config") != cfg:
            raise FreezeError(f"{cfg}: refit 清单属于 {man.get('config')!r}")
        if man.get("plan_sha256") != plan_sha:
            raise FreezeError(f"{cfg}: refit 清单对应的冻结方案已变化，需要重新 refit")
        if man.get("source_sha256") != source:
            raise FreezeError(f"{cfg}: refit 时的源码与当前不同，需要重新 refit")
        if set(man.get("models", {})) != set(ALL_MODELS):
            raise FreezeError(f"{cfg}: refit 清单的模型清单不完整")
        loaded[cfg] = {}
        for m, e in man["models"].items():
            planned = plan["configs"][cfg]["models"][m]["status"]
            if planned == "failed":
                if e.get("status") != "failed" or e.get("kind") != "frozen":
                    raise FreezeError(f"{cfg}/{m}: 冻结时为失败，refit 清单却不一致")
                continue
            if e.get("status") == "failed":
                if e.get("kind") != "refit_error":
                    raise FreezeError(f"{cfg}/{m}: 失败类型 {e.get('kind')!r} 不允许进入评估")
                continue
            f = model_path(paths, cfg, m)
            if not f.exists():
                raise FreezeError(f"{cfg}/{m}: 模型文件缺失")
            if sha256_file(f) != e.get("sha256"):
                raise FreezeError(f"{cfg}/{m}: 模型文件哈希与 refit 清单不符")
            try:
                loaded[cfg][m] = joblib.load(f)
            except Exception as err:
                raise FreezeError(f"{cfg}/{m}: 模型无法加载：{type(err).__name__}: {err}") from err
            if getattr(loaded[cfg][m], "design_sha256_", None) != e.get("design_sha256"):
                raise FreezeError(f"{cfg}/{m}: 模型对象的 design_sha256_ 与 refit 清单不符")
        check_final_design(cfg, man["models"])
        estimable = [c for c in config.PRIMARY_COMPARISONS if c[0] in loaded[cfg] and c[1] in loaded[cfg]]
        if not estimable:
            raise FreezeError(f"{cfg}: 八项主要比较无一可估计，停止")
        manifests[cfg] = man
    return plan_sha, plan, manifests, loaded


# ---------------------------------------------------------------------------
# evaluate：test 访问控制与统一比较（手册 4、5.2、7.2、7.3）
# ---------------------------------------------------------------------------

def log_test_access(paths: Paths, run_id: str, cfg: str | None, event: str, **extra) -> None:
    paths.log.parent.mkdir(parents=True, exist_ok=True)
    record = {"time": now(), "run_id": run_id, "user": getpass.getuser(), "config": cfg,
              "event": event, "code": git_commit(), **extra}
    with open(paths.log, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def check_test_hash(cfg: str, sha: str, expected: str) -> None:
    if sha != expected:
        raise DataContractError(f"test_{cfg}: 文件哈希与冻结时登记不符（登记 {expected[:12]}…，实际 {sha[:12]}…）")


def open_test(cfg: str, allow_test: bool, purpose: str, run_id: str, plan_sha: str,
              expected_sha256: str, paths: Paths = DEFAULT_PATHS) -> pd.DataFrame:
    """唯一读取 restricted/ 的函数。先记意图再碰文件；成功或失败都追加记录。

    文件只读一次：对同一份字节先核对哈希再解析，避免核对与解析之间文件被替换。
    """
    if not allow_test:
        raise PermissionError("读取 test 需要 --allow-test；开发阶段不得读取 test")
    if cfg not in config.CONFIGS:
        raise ValueError(f"未知配置 {cfg!r}")
    if not purpose:
        raise ValueError("读取 test 必须写明 --purpose")
    path = paths.restricted / f"test_{cfg}.csv"
    log_test_access(paths, run_id, cfg, "intent", purpose=purpose, file=path.name,
                    plan_sha256=plan_sha)
    try:
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        check_test_hash(cfg, sha, expected_sha256)
        df = pd.read_csv(io.BytesIO(data))
        if list(df.columns) != EXPECTED_COLUMNS:
            raise DataContractError(f"test_{cfg}: 列顺序与契约不符")
    except Exception as e:
        log_test_access(paths, run_id, cfg, "read_failed", error=f"{type(e).__name__}: {e}")
        raise
    log_test_access(paths, run_id, cfg, "read_ok", sha256=sha, rows=len(df))
    return df


def evaluate_predictions(cfg: str, df: pd.DataFrame, pred_tables: dict[str, pd.DataFrame],
                         n_boot: int | None = None, seed: int | None = None,
                         calibration_edges_by_model: dict | None = None) -> dict:
    """对一份带标签的数据计算全部输出。pred_tables 为 {模型: id,p 表}。

    每张预测表都按 df.id 校验对齐；校验失败的模型记 failed，比较分母不变。
    只有主分析配置的八项主要比较给 Bonferroni 区间；敏感性配置与辅助比较只给 95%。
    校准使用冻结时由验证集确定的边界，不在此重新学习。
    """
    ids = df["id"].to_numpy()
    y = labels_to_int(df["Revenue"], cfg)
    groups = df["group_id"].to_numpy()
    preds, status = {}, []
    for model in ALL_MODELS:
        if model not in pred_tables:
            status.append((model, "failed", "无预测"))
            continue
        try:
            preds[model] = ev.validate_predictions(pred_tables[model], ids, name=f"{cfg}/{model}")
            status.append((model, "ok", ""))
        except ev.PredictionError as e:
            status.append((model, "failed", str(e)))
    is_primary = cfg == config.PRIMARY_CONFIG
    primary = ev.compare_models(
        y, preds, config.PRIMARY_COMPARISONS, groups, adjust=is_primary, n_boot=n_boot, seed=seed,
        n_family=len(config.PRIMARY_COMPARISONS),
        basis_label=None if is_primary else f"95%（{cfg} 敏感性，探索性）")
    aux = ev.compare_models(y, preds, config.AUX_COMPARISONS, groups, adjust=False,
                            n_boot=n_boot, seed=seed)
    status_df = pd.DataFrame(status, columns=["model", "status", "detail"])
    status_df.insert(1, "role", status_df["model"].map(ev.model_role))
    out = {"scores": ev.score_table(y, preds),
           "primary": ev.comparisons_to_frame(primary),
           "aux": ev.comparisons_to_frame(aux),
           "consistency": consistency_table(ids, preds),
           "model_status": status_df}
    for m, edges in (calibration_edges_by_model or {}).items():
        if m in preds:
            t = calibration_table(y, preds[m], edges)
            t.insert(0, "edges_from", "val（冻结）")
            out[f"calibration_{m}"] = t
    return out


def archive_predictions(ids, p, path: Path) -> pd.DataFrame:
    """按可往返的全精度写出预测，再读回作为后续计分的唯一来源。

    写盘或读回失败直接抛出，由调用方停止整批；读回值必须与内存逐位一致。
    """
    df = pd.DataFrame({"id": np.asarray(ids), "p": np.asarray(p, dtype=float)})
    df.to_csv(path, index=False, float_format=PRED_FLOAT_FORMAT)
    back = ev.read_prediction_csv(path, name=str(path))
    if not (np.array_equal(back["id"].to_numpy(), df["id"].to_numpy())
            and np.array_equal(back["p"].to_numpy(), df["p"].to_numpy())):
        raise OSError(f"{path}: 读回的预测与内存不一致")
    return back


def publish_run(paths: Paths, run_id: str, configs, plan_sha: str) -> None:
    """原子切换唯一发布指针 output/LATEST_RUN.json（先写临时文件再 os.replace）。"""
    pointer = paths.output / "LATEST_RUN.json"
    tmp = paths.output / f".LATEST_RUN.{run_id}.tmp"
    tmp.write_text(json.dumps({"run_id": run_id, "dir": f"runs/{run_id}", "published_at": now(),
                               "configs": list(configs), "plan_sha256": plan_sha},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, pointer)


def published_dir(paths: Paths = DEFAULT_PATHS) -> Path | None:
    """当前正式结果所在目录（output/runs/<run_id>）；尚未发布时为 None。"""
    pointer = paths.output / "LATEST_RUN.json"
    if not pointer.exists():
        return None
    return paths.output / json.loads(pointer.read_text(encoding="utf-8"))["dir"]


def run_evaluate(configs=None, allow_test: bool = False, purpose: str = "",
                 paths: Paths = DEFAULT_PATHS, n_boot: int | None = None,
                 verbose: bool = True) -> dict:
    """统一测试。结果写入 output/runs/<run_id>/，成为完整快照后才切换发布指针。

    只有三配置齐全的运行才会发布；只跑部分配置时保留为独立运行（复现/排查用）。
    """
    configs = list(configs or config.CONFIGS)
    if not allow_test:
        raise PermissionError("evaluate 需要 --allow-test；开发阶段不得读取 test")
    if not purpose:
        raise ValueError("evaluate 必须写明 --purpose")
    # —— 以下全部通过后才会打开 test（含模型预加载）——
    plan_sha, plan, manifests, loaded = verify_refit(paths, configs)
    split = load_split_index(paths.split)
    run_id = uuid.uuid4().hex[:12]
    stage = paths.output / "runs" / run_id
    publish = set(configs) == set(config.CONFIGS)
    log_test_access(paths, run_id, None, "run_start", purpose=purpose, configs=configs,
                    plan_sha256=plan_sha, source_sha256=plan["source_sha256"],
                    test_sha256={c: plan["test_sha256"][c] for c in configs},
                    refit_manifests={c: sha256_file(paths.artifacts / c / "refit_manifest.json")
                                     for c in configs},
                    will_publish=publish)
    results = {}
    try:
        tests = {cfg: open_test(cfg, allow_test, purpose, run_id, plan_sha,
                                plan["test_sha256"][cfg], paths) for cfg in configs}
        try:
            identity = check_test_identity(tests, split, paths.test_rows)
        except Exception as e:
            log_test_access(paths, run_id, None, "identity_failed", error=f"{type(e).__name__}: {e}")
            raise
        log_test_access(paths, run_id, None, "identity_ok",
                        rows={r["config"]: r["n"] for r in identity.to_dict(orient="records")})
        for cfg, df in tests.items():
            X = df.drop(columns=NON_FEATURE_COLUMNS)
            cdir = stage / cfg
            (cdir / "preds").mkdir(parents=True, exist_ok=True)
            tables = {}
            for m, fitted in loaded[cfg].items():
                try:
                    p = np.asarray(fitted.predict_proba(X))[:, 1]
                except Exception as err:  # 预测本身失败：该模型不可估计
                    log_test_access(paths, run_id, cfg, "predict_failed", model=m,
                                    error=f"{type(err).__name__}: {err}")
                    continue
                # 写盘失败不在此捕获：停止整批；计分只用读回的归档预测
                tables[m] = archive_predictions(df["id"].to_numpy(), p, cdir / "preds" / f"{m}.csv")
            res = evaluate_predictions(cfg, df, tables, n_boot=n_boot,
                                       calibration_edges_by_model=plan["configs"][cfg]["calibration_edges"])
            for name, frame in res.items():
                frame.to_csv(cdir / f"{name}.csv", index=False, encoding="utf-8")
            cal = {k.removeprefix("calibration_"): v for k, v in res.items() if k.startswith("calibration_")}
            if cal:
                save_calibration_plot(cal, cdir / "calibration.png", f"{cfg} test (bins from validation)")
            (cdir / "run.json").write_text(json.dumps(
                {"run_id": run_id, "plan_sha256": plan_sha, "source_sha256": plan["source_sha256"],
                 "code": git_commit(), "n_boot": n_boot or config.BOOT_N,
                 "boot_seed": config.BOOT_SEED, "test_rows": len(df)},
                ensure_ascii=False, indent=2), encoding="utf-8")
            results[cfg] = res
        (stage / "COMPLETE").write_text(now(), encoding="utf-8")
        if publish:
            publish_run(paths, run_id, configs, plan_sha)
    except Exception as e:
        log_test_access(paths, run_id, None, "run_failed", error=f"{type(e).__name__}: {e}")
        raise
    log_test_access(paths, run_id, None, "run_ok", configs=configs, published=publish)
    if verbose:
        where = "已发布（output/LATEST_RUN.json 指向本次）" if publish else "未发布（只跑了部分配置）"
        print(f"[evaluate] run {run_id} 完成，结果在 {stage}；{where}")
    return results


# ---------------------------------------------------------------------------

def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="小组论文统一入口（D 维护）")
    parser.add_argument("--stage", choices=("check", "dev", "freeze", "refit", "evaluate"), required=True)
    parser.add_argument("--configs", nargs="+", default=list(config.CONFIGS),
                        choices=list(config.CONFIGS))
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--purpose", default="", help="读取 test 的目的，写入访问日志")
    args = parser.parse_args(argv)

    try:
        if args.stage == "check":
            check_data(args.configs)
        elif args.stage == "dev":
            run_dev(args.configs)
        elif args.stage == "freeze":
            run_freeze(args.configs)
        elif args.stage == "refit":
            run_refit(args.configs)
        else:
            run_evaluate(args.configs, args.allow_test, args.purpose)
    except (PermissionError, FreezeError, DataContractError, ValueError) as e:
        sys.exit(f"[{args.stage}] 已停止：{e}")


if __name__ == "__main__":
    main()
