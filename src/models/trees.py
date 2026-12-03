# -*- coding: utf-8 -*-
"""随机森林与 GBDT（D 实现）。规则见手册 1.2、3.4、5.1、5.2、6.2。

模块契约（手册 6.2）
--------------------
    tune(cfg, train_df, val_df, model)  -> {"selected_params", "p_val", "diagnostics"}
    refit(cfg, train_val_df, selected_params, model) -> fitted_pipeline

- 每个候选是完整 Pipeline：raw 特征变换 + 树；变换只在拟合集学习。
- 以验证 log loss 最低选参；与最优差 ≤ 1e-6（按十进制精确比较）
  视为同分，依次优先：较浅 → 叶节点样本较多 → 网格固定顺序。
- 不接收 test，不读任何路径；GBDT 不开启早停。
- 树不经过 PCA/Lasso，不额外加入平方/交互项。

开发阶段运行（只读 data/dev）：

    python -m src.models.trees --configs main keep_dup keep_other

B 的 features.py 已实现时，结果写入 preds/val 与 artifacts/<cfg>/trees；
否则用临时特征，结果只写入 preds/val_debug 与 artifacts/<cfg>/trees_debug，
dev 汇总与冻结流程都不会读取这两个调试目录。
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
import time
from decimal import Decimal

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline

try:
    from .. import config
    from .. import eval as ev
    from .. import features
    from . import temp_raw_features as temp
except ImportError:
    import config
    import eval as ev
    import features
    from models import temp_raw_features as temp

TREE_SEED = config.SEED  # 树内部随机性固定种子
TIE_TOL = Decimal("1e-6")


# 手册 5.1 的搜索网格（各 12 组）
RF_FIXED = {"n_estimators": 500, "n_jobs": -1, "random_state": TREE_SEED}
RF_GRID = {
    "max_depth": [5, 10, None],
    "min_samples_leaf": [5, 20],
    "max_features": ["sqrt", 1.0],
}
GBDT_FIXED = {"random_state": TREE_SEED}  # 其余用 sklearn 默认值，不开早停
GBDT_GRID = {
    "n_estimators": [100, 300],
    "learning_rate": [0.03, 0.1],
    "max_depth": [1, 2, 3],
}
MODELS = ("rf", "gbdt")
# 预测写盘：17 位有效数字可无损往返还原；预测改为单线程后结果逐位确定
PRED_FLOAT_FORMAT = "%.17g"
_DROP = ["id", "group_id", "Revenue"]


def _columns_sha(cols) -> str:
    return hashlib.sha256("\n".join(map(str, cols)).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# raw 特征：优先用 B 的 features.py，未实现时退回临时桥接
# ---------------------------------------------------------------------------

def features_source() -> str:
    """'features.py' 表示 B 的正式实现可用；否则 'temporary'。"""
    probe = pd.DataFrame({c: [0] for c in features.FEATURE_COLUMNS + features.BACKGROUND_COLUMNS})
    try:
        features.fit_features(probe)
        return "features.py"
    except NotImplementedError:
        return "temporary"
    except Exception:
        return "features.py"  # 已实现但不接受这个探针；交给真正拟合时报错


class RawFeatures(BaseEstimator, TransformerMixin):
    """把 raw 设计包成 sklearn 变换器，保证 fit 只看拟合集。"""

    def __init__(self, allow_temporary: bool = True):
        self.allow_temporary = allow_temporary

    def fit(self, X, y=None):
        X = X.drop(columns=[c for c in _DROP if c in X.columns])
        self.source_ = features_source()
        if self.source_ == "temporary":
            if not self.allow_temporary:
                raise RuntimeError("B 的 features.py 尚未实现；正式 refit 不得使用临时特征")
            self.fitted_ = temp.fit_raw(X)
        else:
            self.fitted_ = features.fit_features(X)
        self.columns_ = list(self._transform(X).columns)
        return self

    def _transform(self, X):
        if self.source_ == "temporary":
            return temp.transform_raw(X, self.fitted_)
        return features.transform(X, self.fitted_, design="raw")

    def transform(self, X):
        X = X.drop(columns=[c for c in _DROP if c in X.columns])
        out = self._transform(X)
        if list(out.columns) != self.columns_:
            raise ValueError("transform 产生的列与拟合时不一致")
        return out.to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# 网格与同分规则
# ---------------------------------------------------------------------------

def grid(model: str) -> list[dict]:
    g = RF_GRID if model == "rf" else GBDT_GRID
    keys = list(g)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(g[k] for k in keys))]


def _simplicity_key(params: dict, order: int) -> tuple:
    """同分时的偏好：较浅 → 叶节点样本较多 → 网格固定顺序。"""
    depth = params["max_depth"]
    depth = math.inf if depth is None else depth
    leaf = params.get("min_samples_leaf", 0)
    return (depth, -leaf, order)


def select(model: str, table: pd.DataFrame) -> int | None:
    """返回入选候选在 table 中的位置；全部失败时返回 None。"""
    ok = table[table["status"] == "ok"]
    if ok.empty:
        return None
    best = ok["val_log_loss"].min()
    # 按十进制精确比较：两个成绩各取最短往返十进制表示（repr）再相减，
    # 使“恰差 1e-6”算同分，“哪怕多出 1e-13”也不算同分。
    best_d = Decimal(repr(float(best)))
    tied = ok[[Decimal(repr(float(v))) - best_d <= TIE_TOL for v in ok["val_log_loss"]]]
    keys = [(_simplicity_key(json.loads(r.params), r.order), i) for i, r in tied.iterrows()]
    return min(keys)[1]


def deterministic_predict(pipe: Pipeline) -> Pipeline:
    """拟合可以多线程（各树独立、结果确定）；预测改为单线程，
    避免多线程累加顺序不同带来的 ~1e-16 末位差，使预测逐位可复现。"""
    tree = pipe.named_steps["tree"]
    if hasattr(tree, "n_jobs"):
        tree.set_params(n_jobs=1)
    return pipe


def make_pipeline(model: str, params: dict, allow_temporary: bool = True) -> Pipeline:
    if model == "rf":
        est = RandomForestClassifier(**RF_FIXED, **params)
    elif model == "gbdt":
        est = GradientBoostingClassifier(**GBDT_FIXED, **params)
    else:
        raise ValueError(model)
    return Pipeline([("raw", RawFeatures(allow_temporary)), ("tree", est)])


# ---------------------------------------------------------------------------
# 契约接口
# ---------------------------------------------------------------------------

def tune(cfg: str, train_df: pd.DataFrame, val_df: pd.DataFrame, model: str) -> dict:
    """在 train 上拟合每个候选，在 val 上评分并按规则选参。

    全部候选失败时 selected_params / p_val 为 None，诊断表照常返回。
    """
    y_tr = train_df["Revenue"].astype(int).to_numpy()
    y_va = val_df["Revenue"].astype(int).to_numpy()
    rows, preds, columns = [], {}, {}
    for order, params in enumerate(grid(model)):
        t0 = time.perf_counter()
        row = {"config": cfg, "model": model, "order": order,
               "params": json.dumps(params, sort_keys=True)}
        try:
            pipe = deterministic_predict(make_pipeline(model, params).fit(train_df, y_tr))
            p = pipe.predict_proba(val_df)[:, 1]
            raw = pipe.named_steps["raw"]
            preds[order], columns[order] = p, raw.columns_
            row.update(status="ok", val_log_loss=ev.log_loss(y_va, p),
                       val_auc=ev.roc_auc(y_va, p), val_ap=ev.average_precision(y_va, p),
                       n_features=len(raw.columns_), columns_sha256=_columns_sha(raw.columns_),
                       feature_source=raw.source_)
        except Exception as e:  # 失败保留记录，不静默丢弃
            row.update(status=f"failed: {type(e).__name__}: {e}", val_log_loss=np.nan)
        row["fit_seconds"] = round(time.perf_counter() - t0, 2)
        rows.append(row)
    table = pd.DataFrame(rows)
    pos = select(model, table)
    table["selected"] = False
    diagnostics = {
        "table": table,
        "fixed_params": RF_FIXED if model == "rf" else GBDT_FIXED,
        "sklearn": sklearn.__version__,
        "n_candidates": len(table),
        "n_failed": int((table["status"] != "ok").sum()),
        "total_seconds": float(table["fit_seconds"].sum()),
    }
    if pos is None:
        diagnostics.update(feature_source=None, columns=None, columns_sha256=None)
        return {"selected_params": None, "p_val": None, "diagnostics": diagnostics}
    table.loc[pos, "selected"] = True
    chosen = table.loc[pos]
    order = int(chosen["order"])
    diagnostics.update(feature_source=chosen["feature_source"], columns=columns[order],
                       columns_sha256=chosen["columns_sha256"])
    return {
        "selected_params": json.loads(chosen["params"]),
        "p_val": pd.DataFrame({"id": val_df["id"].to_numpy(), "p": preds[order]}),
        "diagnostics": diagnostics,
    }


def refit(cfg: str, train_val_df: pd.DataFrame, selected_params: dict, model: str,
          allow_temporary: bool = False) -> Pipeline:
    """在 train+val 上从头拟合整条 Pipeline（含特征变换）。不接收 test。

    正式 refit 默认拒绝临时特征；B 的 features.py 就绪后才能运行。
    """
    y = train_val_df["Revenue"].astype(int).to_numpy()
    return deterministic_predict(make_pipeline(model, selected_params, allow_temporary).fit(train_val_df, y))


# ---------------------------------------------------------------------------
# 开发阶段命令行
# ---------------------------------------------------------------------------

def output_dirs(cfg: str, source: str):
    """正式特征写常规目录；临时特征只写调试目录。"""
    if source == "features.py":
        return config.PREDS_DIR / "val" / cfg, config.ARTIFACTS_DIR / cfg / "trees"
    return config.PREDS_DIR / "val_debug" / cfg, config.ARTIFACTS_DIR / cfg / "trees_debug"


SELECTION_RULE = ("验证 log loss 最低；与最优差 ≤ 1e-6（十进制精确比较）视为同分，"
                  "同分时依次取较浅、叶节点样本较多、网格顺序在前")


def selection_record(cfg: str, model: str, res: dict) -> dict:
    """选参记录（字段约定见 run_all.SELECTION_RECORD_FIELDS）。"""
    d = res["diagnostics"]
    table = d["table"]
    candidates = [{"params": json.loads(r.params), "status": r.status,
                   "val_log_loss": None if pd.isna(r.val_log_loss) else float(r.val_log_loss),
                   "selected": bool(r.selected)} for r in table.itertuples()]
    record = {
        "config": cfg, "model": model,
        "status": "ok" if res["p_val"] is not None else "failed",
        "params": res["selected_params"],
        "feature_source": d.get("feature_source"),
        "columns": d.get("columns"),
        "columns_sha256": d.get("columns_sha256"),
        "selection": {"rule": SELECTION_RULE, "grid_size": d["n_candidates"],
                      "n_failed": d["n_failed"], "fixed_params": d["fixed_params"],
                      "candidates": candidates},
        "library": {"sklearn": d["sklearn"]},
    }
    if res["p_val"] is None:
        record["reason"] = f"全部 {d['n_candidates']} 个候选失败"
    return record


def run_dev(configs, models=MODELS) -> dict:
    try:
        from .. import run_all
    except ImportError:
        import run_all
    source = features_source()
    if source != "features.py":
        print("⚠ B 的 features.py 未实现：使用临时特征，结果只写入调试目录，不进入 dev 汇总。")
    out = {}
    for cfg in configs:
        train, val = run_all.load_dev(cfg, "train"), run_all.load_dev(cfg, "val")
        pred_dir, art_dir = output_dirs(cfg, source)
        pred_dir.mkdir(parents=True, exist_ok=True)
        art_dir.mkdir(parents=True, exist_ok=True)
        for model in models:
            # 先删旧产物，保证目录里只留本次运行的结果
            for old in (pred_dir / f"{model}.csv", pred_dir / f"{model}.json",
                        art_dir / f"tuning_{model}.csv"):
                old.unlink(missing_ok=True)
            res = tune(cfg, train, val, model)
            d = res["diagnostics"]
            d["table"].to_csv(art_dir / f"tuning_{model}.csv", index=False, encoding="utf-8")
            record = selection_record(cfg, model, res)
            if res["p_val"] is not None:
                res["p_val"].to_csv(pred_dir / f"{model}.csv", index=False, float_format=PRED_FLOAT_FORMAT)
                record["pred_sha256"] = run_all.sha256_file(pred_dir / f"{model}.csv")
            # 选参记录随预测提交（preds/val 受版本控制），供 dev 核验与冻结
            (pred_dir / f"{model}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            if res["p_val"] is None:
                print(f"[{cfg}/{model}] 全部 {d['n_candidates']} 个候选失败，诊断见 "
                      f"{art_dir / f'tuning_{model}.csv'}")
                out[(cfg, model)] = res
                continue
            best = d["table"].loc[d["table"]["selected"]].iloc[0]
            flag = "  ⚠ 临时特征（调试目录）" if source != "features.py" else ""
            print(f"[{cfg}/{model}] 选中 {res['selected_params']}  "
                  f"val log loss={best['val_log_loss']:.4f}  "
                  f"失败 {d['n_failed']}/{d['n_candidates']}  用时 {d['total_seconds']:.0f}s{flag}")
            out[(cfg, model)] = res
    return out


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="树模型开发阶段调参（只读 data/dev）")
    parser.add_argument("--configs", nargs="+", default=list(config.CONFIGS),
                        choices=list(config.CONFIGS))
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    args = parser.parse_args(argv)
    run_dev(args.configs, args.models)


if __name__ == "__main__":
    main()
