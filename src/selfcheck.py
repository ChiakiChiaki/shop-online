# -*- coding: utf-8 -*-
"""D 的自检：评估、入口与树模块（手册 4、5、6、7）。

- 全程不读取真实 data/restricted/：脚本开始即监视 pandas.read_csv 与 open，
  结束时断言对真实受限目录的访问次数为 0。
- refit → evaluate 的贯通测试在临时目录进行：“测试集”是 val 的复制品，
  模型是合成的 Logistic，所有结果都不代表任何正式结论。

运行：python -m src.selfcheck
"""

from __future__ import annotations

import builtins
import json
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss as sk_log_loss
from sklearn.pipeline import Pipeline

try:
    from . import config, run_all
    from . import eval as ev
    from .models import trees
except ImportError:
    import config, run_all
    import eval as ev
    from models import trees

N_BOOT = 500
_results: list[tuple[str, bool, str]] = []
_restricted_hits: list[str] = []
REAL_RESTRICTED = str(config.RESTRICTED_DIR.resolve())


def check(name: str, ok: bool, detail: str = "") -> None:
    _results.append((name, bool(ok), detail))
    print(f"  [{'通过' if ok else '失败'}] {name}" + (f"：{detail}" if detail else ""))


def expect_error(name: str, fn, exc=ev.PredictionError, contains: str = "") -> None:
    try:
        fn()
    except exc as e:
        ok = contains in str(e)
        check(name, ok, f"已拒绝（{str(e)[:46]}…）" if ok else f"报错信息不符：{e}")
    except Exception as e:
        check(name, False, f"报错类型不符：{type(e).__name__}: {e}")
    else:
        check(name, False, "没有报错")


# ---------------------------------------------------------------------------
# 监视真实受限目录的访问
# ---------------------------------------------------------------------------

def _install_spy():
    orig_read_csv, orig_open = pd.read_csv, builtins.open

    def _note(target):
        try:
            s = str(Path(target).resolve())
        except Exception:
            return
        if s.startswith(REAL_RESTRICTED):
            _restricted_hits.append(s)

    def read_csv(path, *a, **k):
        if isinstance(path, (str, Path)):
            _note(path)
        return orig_read_csv(path, *a, **k)

    def open_(file, *a, **k):
        if isinstance(file, (str, Path)):
            _note(file)
        return orig_open(file, *a, **k)

    pd.read_csv, builtins.open = read_csv, open_
    return lambda: (setattr(pd, "read_csv", orig_read_csv), setattr(builtins, "open", orig_open))


# ---------------------------------------------------------------------------
# 合成模型（可被 joblib 序列化）
# ---------------------------------------------------------------------------

def dummy_refit(cfg, df, params, model):
    cols = ["ProductRelated", "ProductRelated_Duration", "Administrative"]
    c = params.get("C", 1.0) if model not in ("base", "pca_k6") else 1.0
    pipe = Pipeline([("sel", ColumnTransformer([("num", "passthrough", cols)])),
                     ("lr", LogisticRegression(C=c, max_iter=2000))])
    pipe.fit(df, df["Revenue"].astype(int))
    if model in config.SHARED_MATRIX_MODELS:
        pipe.design_sha256_ = f"合成最终矩阵-{cfg}"
    return pipe


def fake_preds(y: np.ndarray, models, seed: int = 0) -> dict[str, np.ndarray]:
    """信号强度随模型递增的假概率，只用于检查流程，不代表任何结果。"""
    rng = np.random.default_rng(seed)
    base = y.mean()
    return {m: np.clip(base + 0.2 * k * (y - base) + rng.normal(0, 0.05, y.size), 0.01, 0.99)
            for k, m in enumerate(models)}


@contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


# ---------------------------------------------------------------------------

def section_data():
    print("1. 数据契约与开发数据入口")
    run_all.check_data(verbose=False)
    check("六份开发文件、人数、成员关系全部符合契约", True)

    def mutated(fn):
        def loader(cfg, part):
            df = run_all.load_dev(cfg, part)
            return fn(cfg, part, df)
        return loader

    expect_error("main/val 少一行被拒",
                 lambda: run_all.check_data(loader=mutated(
                     lambda c, p, d: d.iloc[1:] if (c, p) == ("main", "val") else d), verbose=False),
                 run_all.DataContractError, "应有")
    expect_error("Revenue=2 被拒",
                 lambda: run_all.check_data(loader=mutated(
                     lambda c, p, d: d.assign(Revenue=2) if (c, p) == ("main", "val") else d),
                     verbose=False), run_all.DataContractError, "Revenue")

    dup_val = run_all.load_dev("keep_dup", "val")
    second = dup_val[dup_val["id"] != dup_val["group_id"]].iloc[0]

    def swap_first(c, p, d):
        if (c, p) != ("main", "val"):
            return d
        d = d.copy()
        i = d.index[d["group_id"] == second["group_id"]][0]
        d.loc[i] = second.values
        return d
    expect_error("main 保留了非首行被拒",
                 lambda: run_all.check_data(loader=mutated(swap_first), verbose=False),
                 run_all.DataContractError, "首行")

    expect_error("load_dev 拒绝路径穿越的配置名",
                 lambda: run_all.load_dev("../restricted/test_main", "val"), ValueError, "未知配置")
    expect_error("load_dev 拒绝 part=test",
                 lambda: run_all.load_dev("main", "test"), ValueError, "只允许")


def section_predictions():
    print("\n2. 预测校验（id,p 一对一）")
    val = run_all.load_dev("main", "val")
    ids = val["id"].to_numpy()
    p = np.linspace(0.01, 0.99, len(ids))       # 每个 id 概率都不同
    df = pd.DataFrame({"id": ids, "p": p})
    shuffled = df.sample(frac=1, random_state=1).reset_index(drop=True)
    check("打乱后逐 id 还原（概率各不相同）", np.array_equal(ev.validate_predictions(shuffled, ids), p))
    kept_index = df.sample(frac=1, random_state=2)          # 保留打乱后的 pandas 索引
    check("保留非默认索引的合法表照常按 id 对齐", np.array_equal(ev.validate_predictions(kept_index, ids), p))
    expect_error("少一行", lambda: ev.validate_predictions(df.iloc[1:].reset_index(drop=True), ids))
    expect_error("多一行", lambda: ev.validate_predictions(
        pd.concat([df, pd.DataFrame({"id": [99999], "p": [0.1]})], ignore_index=True), ids))
    expect_error("重复 id", lambda: ev.validate_predictions(
        pd.concat([df.iloc[1:], df.iloc[[1]]], ignore_index=True), ids))
    expect_error("p 越界", lambda: ev.validate_predictions(df.assign(p=1.2), ids))
    expect_error("p 缺失", lambda: ev.validate_predictions(df.assign(p=np.nan), ids))
    expect_error("p 为字符串", lambda: ev.validate_predictions(df.assign(p="oops"), ids))
    expect_error("列名不对", lambda: ev.validate_predictions(df.rename(columns={"p": "prob"}), ids))
    expect_error("预测 id 为浮点", lambda: ev.validate_predictions(df.assign(id=ids + 0.0), ids))
    expect_error("参照 id 为非整数浮点", lambda: ev.validate_predictions(
        pd.DataFrame({"id": [1, 2], "p": [.1, .2]}), [1.1, 2.9]))

    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "x.csv"
        f.write_text("id,p\n101,1,0.9\n", encoding="utf-8")
        expect_error("CSV 数据行多一个字段", lambda: ev.load_predictions(f, [1]), contains="字段")
        f.write_text("id,p\n1,oops\n", encoding="utf-8")
        expect_error("CSV 中 p 非数值（归为 PredictionError）", lambda: ev.load_predictions(f, [1]))
        f.write_text("id,p\nabc,0.1\n", encoding="utf-8")
        expect_error("CSV 中 id 非整数（归为 PredictionError）", lambda: ev.load_predictions(f, [1]))
        f.write_text("id,p\n--1,0.1\n", encoding="utf-8")
        expect_error("CSV 中 id='--1'（归为 PredictionError）", lambda: ev.load_predictions(f, [1]))
        f.write_text("id,p\n99999999999999999999999,0.1\n", encoding="utf-8")
        expect_error("CSV 中 id 超出 int64（归为 PredictionError）", lambda: ev.load_predictions(f, [1]),
                     contains="int64")
        f.write_text("id,p\n2,0.9\n1,0.1\n", encoding="utf-8")
        check("CSV 合法时按参照 id 顺序返回", np.array_equal(ev.load_predictions(f, [1, 2]), [0.1, 0.9]))

    print("\n3. 指标")
    y = val["Revenue"].astype(int).to_numpy()
    q = np.clip(y * 0.6 + 0.2, 0, 1)
    check("log loss 与 sklearn 一致", np.isclose(ev.log_loss(y, q), sk_log_loss(y, q)))
    check("p=0/1 截断后有限", np.isfinite(ev.log_loss(y, 1 - y)))
    check("单一标签 AUC/AP 为 nan", np.isnan(ev.roc_auc(np.zeros(5), np.linspace(0, 1, 5)))
          and np.isnan(ev.average_precision(np.zeros(5), np.linspace(0, 1, 5))))
    expect_error("指标拒绝 pandas Series（防索引错位）",
                 lambda: ev.log_loss(np.array([0, 1]), pd.Series([0.9, 0.1], index=[2, 1])), TypeError)
    expect_error("指标拒绝 (n,1) 形状（防广播）",
                 lambda: ev.log_loss(np.array([0, 1]), np.array([[0.1], [0.9]])), ValueError)
    expect_error("标签非 0/1 被拒", lambda: ev.log_loss(np.array([0, 2]), np.array([.1, .9])), ValueError)


def section_bootstrap():
    print("\n4. 配对 Bootstrap（组大小不等，显式展开逐次核对）")
    sizes = [1, 2, 3, 1, 4, 1, 2]
    groups = np.repeat(np.arange(100, 100 + len(sizes)), sizes)
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, groups.size)
    pa, pb = rng.uniform(0.05, 0.95, groups.size), rng.uniform(0.05, 0.95, groups.size)
    la, lb = ev.row_log_loss(y, pa), ev.row_log_loss(y, pb)
    got = ev.bootstrap_deltas(y, {"a": pa, "b": pb}, [("a", "b")], groups, n_boot=300, seed=7)[("a", "b")]

    uniq = pd.unique(groups)
    rows_of = {g: np.flatnonzero(groups == g) for g in uniq}
    counts = np.random.default_rng(7).multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=300)
    explicit, groupmean = [], []
    for c in counts:
        rows = np.concatenate([np.tile(rows_of[g], k) for g, k in zip(uniq, c) if k])
        explicit.append(la[rows].mean() - lb[rows].mean())
        gm = [(la[rows_of[g]] - lb[rows_of[g]]).mean() for g, k in zip(uniq, c) for _ in range(k)]
        groupmean.append(np.mean(gm))
    check("与“复制抽中组的全部行再求平均”逐次一致", np.allclose(got, explicit))
    check("与“各组等权平均”不同（测试能区分两种口径）", not np.allclose(got, groupmean))
    again = ev.bootstrap_deltas(y, {"a": pa, "b": pb}, [("a", "b")], groups, n_boot=300, seed=7)[("a", "b")]
    check("同一种子完全可复现", np.array_equal(got, again))
    expect_error("group_id 缺失被拒",
                 lambda: ev.bootstrap_deltas(np.array([0, 1, 1]), {"a": np.full(3, .5), "b": np.full(3, .4)},
                                             [("a", "b")], [1, 2, None], n_boot=5, seed=0), ValueError, "缺失")

    print("\n5. Bonferroni 分位点与失败模型")
    dup = run_all.load_dev("keep_dup", "val")
    yd, g = dup["Revenue"].astype(int).to_numpy(), dup["group_id"].to_numpy()
    preds = fake_preds(yd, config.MODELS)
    draws = ev.bootstrap_deltas(yd, preds, config.PRIMARY_COMPARISONS, g, n_boot=N_BOOT)
    full = {(r.ref, r.new): r for r in ev.compare_models(
        yd, preds, config.PRIMARY_COMPARISONS, g, n_boot=N_BOOT, n_family=8)}
    c = ("background", "base")
    check("调整区间 = 0.003125/0.996875 分位点",
          np.allclose(full[c].ci_adjusted, np.quantile(draws[c], [0.003125, 0.996875])))
    check("95% 区间 = 0.025/0.975 分位点",
          np.allclose(full[c].ci95, np.quantile(draws[c], [0.025, 0.975])))
    no_lasso = {k: v for k, v in preds.items() if k != "lasso"}
    part = {(r.ref, r.new): r for r in ev.compare_models(
        yd, no_lasso, config.PRIMARY_COMPARISONS, g, n_boot=N_BOOT, n_family=8)}
    check("缺 lasso 记 failed，仍为 8 行", part[("extended", "lasso")].status.startswith("failed")
          and len(part) == 8)
    check("删除 lasso 前后其余 7 项调整区间完全相同",
          all(np.allclose(part[k].ci_adjusted, full[k].ci_adjusted) for k in part if k[1] != "lasso"))

    print("\n6. Δ 方向与判读")
    y = dup["Revenue"].astype(int).to_numpy()
    p0, good = np.full(y.size, y.mean()), np.clip(y * 0.5 + 0.1, 0, 1)
    r = ev.paired_bootstrap(y, p0, good, g, n_boot=N_BOOT)
    check("更好的新模型 Δ>0 且判为实质改善",
          r["delta_point"] > 0 and r["judgements"]["δ=0.005"].startswith("实质改善"))
    same = ev.paired_bootstrap(y, good, good, g, n_boot=N_BOOT)
    check("相同预测 Δ=0、证据不足", same["delta_point"] == 0
          and same["judgements"]["δ=0.005"] == "方向证据不足")
    check("4.2 严格不等号：L 恰等于 δ 不算实质改善",
          ev.judge_direction(0.005, 0.02, 0.005) == "改善方向，未确认超过边际")
    check("PCA 非劣：L 恰等于 −δ 不成立", ev.judge_noninferior(-0.005, 0.005) != "非劣成立")


def section_outputs():
    print("\n7. 按配置区分的输出口径与 PCA6 一致性")
    out = {}
    for cfg in ("main", "keep_dup"):
        v = run_all.load_dev(cfg, "val")
        y = v["Revenue"].astype(int).to_numpy()
        fp = fake_preds(y, config.MODELS + ("pca_k3",))
        fp["pca_k6"] = np.clip(fp["base"] + 1e-7, 0, 1)
        tables = {m: pd.DataFrame({"id": v["id"].to_numpy(), "p": p})
                  .sample(frac=1, random_state=5).reset_index(drop=True) for m, p in fp.items()}
        out[cfg] = run_all.evaluate_predictions(cfg, v, tables, n_boot=N_BOOT)
    m, d = out["main"], out["keep_dup"]
    check("main 主要比较 8 行且有 Bonferroni 区间", len(m["primary"]) == 8 and "ci_adj_low" in m["primary"])
    check("keep_dup 主要比较只有 95% 区间、标为敏感性探索",
          "ci_adj_low" not in d["primary"] and d["primary"]["判读依据"].str.contains("敏感性").all())
    check("辅助比较恰为 3 项、只有 95%", len(m["aux"]) == 3 and "ci_adj_low" not in m["aux"]
          and "pca_k6" not in set(m["aux"]["new"]))
    check("PCA6 一致性（差 1e-7）通过", bool(m["consistency"]["passed"].iloc[0]))
    check("成绩表九类主模型在前", list(m["scores"]["role"][:9]) == ["主模型"] * 9)

    v = run_all.load_dev("main", "val")
    y = v["Revenue"].astype(int).to_numpy()
    base = np.where(y == 1, 0.7, 0.2).astype(float)
    i, j = np.flatnonzero(y == 0)[:2]
    base[i], base[j] = 0.1, 0.3
    k6 = base.copy()
    k6[i], k6[j] = base[j], base[i]          # 同标签两行互换概率：平均损失不变
    same_loss = np.isclose(ev.log_loss(y, base), ev.log_loss(y, k6))
    res = ev.consistency_check(v["id"].to_numpy(), base, k6)
    check("平均损失相同但逐行不同 → 一致性检查不通过", same_loss and not res["passed"],
          f"最大差 {res['max_abs_diff']:.2f} @ id {res['at_id']}")


def section_trees():
    print("\n8. 树模型模块")
    check("RF/GBDT 网格各 12 组", len(trees.grid("rf")) == 12 and len(trees.grid("gbdt")) == 12)

    def table(rows):
        return pd.DataFrame([{"status": "ok", "val_log_loss": ll, "order": o,
                              "params": json.dumps(p)} for o, (ll, p) in enumerate(rows)])
    t = table([(0.300001, {"max_depth": 10, "min_samples_leaf": 5}),
               (0.300000, {"max_depth": None, "min_samples_leaf": 5})])
    check("十进制恰差 1e-6 视为同分 → 选较浅", trees.select("rf", t) == 0)
    t = table([(0.3000010000005, {"max_depth": 10, "min_samples_leaf": 5}),
               (0.3, {"max_depth": None, "min_samples_leaf": 5})])
    check("刚超过 1e-6（多 5e-13）→ 按 log loss 选", trees.select("rf", t) == 1)
    t = table([(0.3000010000004, {"max_depth": 10, "min_samples_leaf": 5}),
               (0.3, {"max_depth": None, "min_samples_leaf": 5})])
    check("多出 4e-13（舍入 12 位会误判）→ 不算同分", trees.select("rf", t) == 1)
    t = table([(0.3, {"max_depth": 5, "min_samples_leaf": 5}),
               (0.3, {"max_depth": 5, "min_samples_leaf": 20})])
    check("同深度 → 叶节点样本较多者", trees.select("rf", t) == 1)
    t = table([(0.3, {"max_depth": 2}), (0.3, {"max_depth": 2})])
    check("其余相同 → 网格顺序在前者", trees.select("gbdt", t) == 0)

    train = run_all.load_dev("main", "train")
    val = run_all.load_dev("main", "val")
    small = train.sample(1500, random_state=0)
    params = {"max_depth": 5, "min_samples_leaf": 20, "max_features": "sqrt"}

    def fit_small():
        pipe = trees.make_pipeline("rf", params)
        pipe.set_params(tree__n_estimators=50)
        return trees.deterministic_predict(pipe.fit(small, small["Revenue"].astype(int)))
    rf = fit_small()
    raw = rf.named_steps["raw"]
    if raw.source_ == "temporary":
        share = small["TrafficType"].value_counts(normalize=True)
        check("TrafficType 合并只按拟合集频数学习",
              raw.fitted_["traffic_keep"] == sorted(share[share >= config.TRAFFIC_MIN_SHARE].index))
        check("临时特征不含固定基线列（May/Returning/TrafficType=2）",
              not {"Month=May", "VisitorType=Returning_Visitor", "TrafficType=2"} & set(raw.columns_))
        expect_error("正式 refit 拒绝临时特征",
                     lambda: trees.refit("main", small, params, "rf"), RuntimeError, "临时")
    else:
        share = small["TrafficType"].value_counts(normalize=True)
        f = raw.fitted_
        check("正式 features.py：TrafficType 合并只按拟合集频数学习",
              f.traffic_retained == sorted(share[share >= config.TRAFFIC_MIN_SHARE].index)
              and f.n_fit == len(small))
        check("正式 features.py：raw 列与 B 的 design_columns 一致",
              raw.columns_ == trees.features.design_columns(f, "raw"))
        with patched(trees, "features_source", lambda: "temporary"):
            expect_error("即使 B 已交付，临时特征仍不得用于正式 refit",
                         lambda: trees.refit("main", small, params, "rf"), RuntimeError, "临时")
        full = trees.refit("main", small, params, "rf")
        check("正式特征下 refit 可运行", full.named_steps["raw"].source_ == "features.py")
    p1 = rf.predict_proba(val)[:, 1]
    check("固定种子重复拟合预测逐位一致", np.array_equal(p1, fit_small().predict_proba(val)[:, 1]))
    check("预测不依赖 id/group_id/Revenue 列",
          np.allclose(p1, rf.predict_proba(val.drop(columns=["id", "group_id", "Revenue"]))[:, 1]))

    with patched(trees, "RF_GRID", {"max_depth": [-1], "min_samples_leaf": [5], "max_features": ["sqrt"]}):
        res = trees.tune("main", small, val, "rf")
    check("全部候选失败时返回 None 并保留诊断表",
          res["selected_params"] is None and res["p_val"] is None
          and res["diagnostics"]["table"]["status"].str.startswith("failed").all())
    with patched(trees, "RF_GRID", {"max_depth": [3], "min_samples_leaf": [20], "max_features": ["sqrt"]}), \
            patched(trees, "RF_FIXED", {**trees.RF_FIXED, "n_estimators": 20}):
        res = trees.tune("main", small, val, "rf")
    d = res["diagnostics"]
    check("选参记录保存有序列名与哈希",
          d["columns"] and d["columns_sha256"] == run_all.columns_sha(d["columns"]))
    check("临时特征的产物路由到调试目录",
          "val_debug" in str(trees.output_dirs("main", "temporary")[0])
          and "val_debug" not in str(trees.output_dirs("main", "features.py")[0]))


def write_pred(pdir: Path, cfg: str, model: str, ids, p, record: dict | None = None, **extra):
    """写一份预测与（可选）选参记录；record=None 表示不写记录。"""
    pdir.mkdir(parents=True, exist_ok=True)
    csv = pdir / f"{model}.csv"
    pd.DataFrame({"id": ids, "p": p}).to_csv(csv, index=False, float_format="%.12g")
    if record is not None:
        rec = {"config": cfg, "model": model, "status": "ok", "params": run_all.param_grid(model)[0],
               "feature_source": "features.py", "columns_sha256": "synthetic",
               "pred_sha256": run_all.sha256_file(csv), **record, **extra}
        (pdir / f"{model}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")


def write_failed(pdir: Path, cfg: str, model: str, reason: str = "合成：冻结前不收敛"):
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / f"{model}.csv").unlink(missing_ok=True)
    (pdir / f"{model}.json").write_text(json.dumps(
        {"config": cfg, "model": model, "status": "failed", "reason": reason}, ensure_ascii=False),
        encoding="utf-8")


def section_registry(tmp: Path):
    print("\n8b. refit 注册表（真实模块，只用开发数据）")
    import joblib
    for m, mod in config.MODEL_REFIT_MODULES.items():
        fn = run_all._refit_callable(m, None)
        check(f"注册表 {m} → {mod}.refit 可导入", callable(fn))
    tv = pd.concat([run_all.load_dev("main", "train"), run_all.load_dev("main", "val")], ignore_index=True)
    X = run_all.load_dev("main", "val").drop(columns=run_all.NON_FEATURE_COLUMNS)
    designs = {}
    for m in ("base", "extended", "pca_selected", "ridge"):
        rec = json.loads((config.PREDS_DIR / "val" / "main" / f"{m}.json").read_text(encoding="utf-8"))
        try:
            fitted = run_all._refit_callable(m, None)("main", tv, rec["params"], m)
            joblib.dump(fitted, tmp / f"{m}.joblib")
            back = joblib.load(tmp / f"{m}.joblib")
            p0, p1 = fitted.predict_proba(X)[:, 1], back.predict_proba(X)[:, 1]
            ok = np.array_equal(p0, p1) and len(p0) == len(X) and np.all((p0 > 0) & (p0 < 1))
            has = bool(getattr(fitted, "design_sha256_", None))
            cols, csha = run_all.fitted_columns("main", m, fitted)
            ok = ok and bool(cols) and "Intercept" not in cols and csha == getattr(fitted, "columns_sha256_", None)
            designs[m] = getattr(fitted, "design_sha256_", None)
            ok = ok and (has if m in config.SHARED_MATRIX_MODELS else True)
            detail = ""
        except Exception as e:
            ok, detail = False, f"{type(e).__name__}: {e}"
        check(f"main/{m}：按选参记录 params 在 train+val 重拟合、joblib 往返预测一致、清单列名与列哈希可取得"
              + ("、带 design_sha256_" if m in config.SHARED_MATRIX_MODELS else ""), ok, detail)
    class Liar:
        columns, columns_sha256_ = ["a", "b"], "0" * 64
    expect_error("对象自报的列哈希与列名不符：拒绝", lambda: run_all.fitted_columns("main", "x", Liar()),
                 run_all.FreezeError, "columns_sha256_")
    check("main：ridge 与 extended 重拟合的最终矩阵哈希相同（B、C 模块对接）",
          designs.get("ridge") is not None and designs.get("ridge") == designs.get("extended"))


def section_module_selftests():
    print("\n8c. 各模型模块自带的合成反例测试（不读任何数据）")
    import contextlib
    import io as _io
    from .models import logistic_selftest, pca_shrink
    buf = _io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            code = logistic_selftest.main()
        n = len(logistic_selftest.RESULTS)
        check(f"B：logistic_selftest（LR 检验前提、未见 TrafficType）{n} 项全部通过", code == 0 and n > 0,
              buf.getvalue().strip().splitlines()[-1] if buf.getvalue().strip() else "")
    except Exception as e:
        check("B：logistic_selftest 可运行", False, f"{type(e).__name__}: {e}")
    try:
        with contextlib.redirect_stdout(_io.StringIO()):
            pca_shrink.selftest()
        check("C：pca_shrink.selftest（Lasso 选中频率分母排除无变异/共线列）通过", True)
    except Exception as e:
        check("C：pca_shrink.selftest 通过", False, f"{type(e).__name__}: {e}")


def section_dev(tmp: Path):
    print("\n9. dev 汇总：选参记录核验与重跑不留旧结果")
    paths = run_all.Paths(preds=tmp / "preds", artifacts=tmp / "artifacts", output=tmp / "output",
                          restricted=tmp / "restricted", log=tmp / "output" / "log.jsonl",
                          plan=tmp / "configs" / "frozen.json")
    v = run_all.load_dev("main", "val")
    ids = v["id"].to_numpy()
    pdir = paths.preds / "val" / "main"
    fp = fake_preds(v["Revenue"].astype(int).to_numpy(), list(run_all.ALL_MODELS))
    write_pred(pdir, "main", "base", ids, fp["base"])                         # B/C 模型无记录
    write_pred(pdir, "main", "rf", ids, fp["rf"])                             # 树无记录
    write_pred(pdir, "main", "gbdt", ids, fp["gbdt"], {}, feature_source="temporary")
    write_pred(pdir, "main", "quad", ids, fp["quad"], {}, pred_sha256="0" * 64)
    write_pred(pdir, "main", "extended", ids, fp["extended"], {}, config="keep_dup")
    write_pred(pdir, "main", "background", ids, fp["background"])
    write_failed(pdir, "main", "background")
    pd.DataFrame({"id": ids, "p": fp["background"]}).to_csv(pdir / "background.csv", index=False)
    write_failed(pdir, "main", "ridge")
    s = run_all.run_dev(["main"], paths, verbose=False)["main"]["status"]
    check("B/C 模型缺记录：照常计分并提示", s["base"] == "ok")
    check("树缺记录被拒收", s["rf"] == "拒收")
    check("临时特征记录被拒收", s["gbdt"] == "拒收")
    check("预测与记录哈希不符被拒收（防错配）", s["quad"] == "拒收")
    check("记录身份与目录不符被拒收", s["extended"] == "拒收")
    check("登记失败却仍有预测被拒收", s["background"] == "拒收")
    check("登记失败且无预测 → 登记失败", s["ridge"] == "登记失败")
    write_pred(pdir, "main", "rf", ids, fp["rf"], {})
    (pdir / "base.csv").unlink()
    run_all.run_dev(["main"], paths, verbose=False)
    scored = set(pd.read_csv(paths.artifacts / "main" / "val_scores.csv")["model"])
    check("重跑后旧 base 成绩不残留、带合格记录的 rf 计分", scored == {"rf"})
    check("val 校准表与图已生成", (paths.artifacts / "main" / "val_calibration_rf.csv").exists()
          and (paths.artifacts / "main" / "val_calibration.png").exists())


def pub(paths, cfg="main") -> Path:
    d = run_all.published_dir(paths)
    return (d / cfg) if d else paths.output / "__unpublished__" / cfg


def published_run_id(paths) -> str | None:
    f = pub(paths) / "run.json"
    try:
        return json.loads(f.read_text(encoding="utf-8"))["run_id"]
    except Exception:
        return None


def write_test_hashes(paths, configs=config.CONFIGS, extra: str = "") -> None:
    """按 sha256sum 格式登记临时 test 文件的哈希（模拟 A 的登记文件）。"""
    lines = [f"{run_all.sha256_file(paths.restricted / f'test_{c}.csv')}  data/restricted/test_{c}.csv"
             for c in configs]
    paths.test_hashes.write_text("\n".join(lines) + "\n" + extra, encoding="utf-8")


def section_freeze_and_eval(tmp: Path):
    print("\n10. 冻结 → refit → evaluate（临时目录；合成切分表把 val 标为 test；合成模型）")
    split = pd.read_csv(config.SPLIT_PATH)
    split["split"] = split["split"].map({"val": "test", "test": "val"}).fillna(split["split"])
    split_path = tmp / "split_swapped.csv"
    split.to_csv(split_path, index=False)
    paths = run_all.Paths(
        preds=tmp / "preds2", artifacts=tmp / "artifacts2", output=tmp / "output2",
        restricted=tmp / "restricted2", log=tmp / "output2" / "test_access.log",
        plan=tmp / "configs2" / "frozen.json", split=split_path,
        test_hashes=tmp / "restricted_test2.sha256",
        test_rows={c: config.EXPECTED_DEV_ROWS[(c, "val")] for c in config.CONFIGS},
        require_clean_code=False)
    paths.restricted.mkdir(parents=True)
    for cfg in config.CONFIGS:
        shutil.copy(config.DEV_DIR / cfg / "val.csv", paths.restricted / f"test_{cfg}.csv")

    tree_params = {"rf": {"max_depth": 5, "min_samples_leaf": 20, "max_features": "sqrt"},
                   "gbdt": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 2}}
    fps = {}
    for cfg in config.CONFIGS:
        v = run_all.load_dev(cfg, "val")
        fp = fake_preds(v["Revenue"].astype(int).to_numpy(), list(run_all.ALL_MODELS), seed=1)
        fp["pca_k6"] = np.clip(fp["base"] + 1e-7, 0, 1)
        fps[cfg] = (v["id"].to_numpy(), fp)
        pdir = paths.preds / "val" / cfg
        for m, p in fp.items():
            extra = {"params": tree_params.get(m) or run_all.param_grid(m)[0]}
            if m in config.SHARED_MATRIX_MODELS:
                extra["design_sha256"] = "same-extended-matrix"
            write_pred(pdir, cfg, m, v["id"], p, extra)
        write_failed(pdir, cfg, "lasso")
    registry = {m: dummy_refit for m in run_all.ALL_MODELS}
    main_dir = paths.preds / "val" / "main"

    def freeze():
        return run_all.run_freeze(paths=paths, verbose=False)

    def log_lines():
        return paths.log.read_text(encoding="utf-8").splitlines() if paths.log.exists() else []

    def evaluate(**kw):
        return run_all.run_evaluate(allow_test=True, purpose="自检", paths=paths,
                                    n_boot=kw.pop("n_boot", 50), verbose=False, **kw)

    # —— 冻结前的拦截 ——
    expect_error("缺 test 哈希登记不能冻结", freeze, run_all.FreezeError, "缺少 test 哈希登记")
    write_test_hashes(paths, configs=("main", "keep_dup"))
    expect_error("test 哈希登记缺一套配置不能冻结", freeze, run_all.FreezeError, "缺少配置")
    write_test_hashes(paths, extra="not-a-hash  data/restricted/test_main.csv\n")
    expect_error("test 哈希登记格式不符不能冻结", freeze, run_all.FreezeError, "格式不符")
    write_test_hashes(paths, extra=f"{'0' * 64}  data/restricted/test_main.csv\n")
    expect_error("test 哈希登记重复不能冻结", freeze, run_all.FreezeError, "重复")
    write_test_hashes(paths)
    registry_text = paths.test_hashes.read_text(encoding="utf-8")
    saved = (main_dir / "base.json").read_text(encoding="utf-8")
    (main_dir / "base.json").unlink()
    expect_error("缺选参记录不能冻结", freeze, run_all.FreezeError, "缺选参记录")
    (main_dir / "base.json").write_text(saved, encoding="utf-8")
    ids, fp = fps["main"]
    write_pred(main_dir, "main", "rf", ids, fp["rf"], {"params": {**tree_params["rf"], "max_depth": 999}})
    expect_error("树参数在网格外不能冻结", freeze, run_all.FreezeError, "网格")
    write_pred(main_dir, "main", "rf", ids, fp["rf"], {"params": tree_params["rf"]})
    shared = {"design_sha256": "same-extended-matrix"}
    write_pred(main_dir, "main", "ridge", ids, fp["ridge"], {"params": {"C": 0.5}, **shared})
    expect_error("ridge 的 C 不在网格内不能冻结", freeze, run_all.FreezeError, "网格")
    write_pred(main_dir, "main", "ridge", ids, fp["ridge"], shared)
    write_pred(main_dir, "main", "pca_selected", ids, fp["pca_selected"], {"params": {"k": 4}})
    expect_error("PCA 参数缺统一迭代设定不能冻结", freeze, run_all.FreezeError, "网格")
    write_pred(main_dir, "main", "pca_selected", ids, fp["pca_selected"], {})
    write_pred(main_dir, "main", "base", ids, fp["base"], {"params": {"maxiter": 500, "tol": 1e-8}})
    expect_error("base 迭代上限与统一设定不同不能冻结", freeze, run_all.FreezeError, "网格")
    write_pred(main_dir, "main", "base", ids, fp["base"], {"params": run_all.param_grid("base")[0]})
    write_pred(main_dir, "main", "ridge", ids, fp["ridge"], {"design_sha256": "another-matrix"})
    expect_error("extended/ridge/lasso 矩阵不一致不能冻结", freeze, run_all.FreezeError, "design_sha256")
    write_pred(main_dir, "main", "ridge", ids, fp["ridge"], {"design_sha256": "same-extended-matrix"})
    write_pred(main_dir, "main", "pca_k6", ids, np.clip(fp["base"] + 0.01, 0, 1), {})
    expect_error("PCA6 一致性未通过不能冻结", freeze, run_all.FreezeError, "一致性")
    write_pred(main_dir, "main", "pca_k6", ids, fp["pca_k6"], {})


    plan = freeze()
    check("冻结方案记录三份 test 哈希且与登记一致",
          plan["test_sha256"] == {c: run_all.sha256_file(paths.restricted / f"test_{c}.csv")
                                  for c in config.CONFIGS})
    check("冻结方案生成：lasso 记为登记失败，其余带选参记录哈希",
          plan["configs"]["main"]["models"]["lasso"]["status"] == "failed"
          and all("selection_sha256" in e for e in plan["configs"]["main"]["models"].values()))
    check("冻结方案含校准边界（base/rf/gbdt）",
          set(plan["configs"]["main"]["calibration_edges"]) == set(config.CALIBRATION_MODELS))

    plan_text0 = paths.plan.read_text(encoding="utf-8")

    def with_plan(edit, name, contains):
        p = json.loads(plan_text0)
        edit(p)
        paths.plan.write_text(json.dumps(p, ensure_ascii=False), encoding="utf-8")
        expect_error(name, lambda: run_all.run_refit(paths=paths, registry=registry, verbose=False),
                     run_all.FreezeError, contains)
        paths.plan.write_text(plan_text0, encoding="utf-8")

    with_plan(lambda p: p["configs"]["main"]["models"]["rf"]["params"].update(min_samples_leaf=5),
              "方案参数改成网格内另一组（与选参记录不符）", "params")
    with_plan(lambda p: p["configs"]["main"].pop("dev_consistency"),
              "方案缺 PCA6 一致性记录", "一致性检查记录")
    with_plan(lambda p: p["configs"]["main"].update(dev_consistency=[]),
              "方案中 PCA6 记录为空", "一致性检查缺失")
    rf_csv = main_dir / "rf.csv"
    csv0 = rf_csv.read_bytes()
    rf_csv.write_bytes(csv0.replace(b",0.", b",0.0", 1))
    expect_error("冻结后验证预测被改：拒绝 refit",
                 lambda: run_all.run_refit(paths=paths, registry=registry, verbose=False),
                 run_all.FreezeError, "pred_sha256")
    rf_csv.write_bytes(csv0)
    with patched(run_all, "source_sha256", lambda: "1" * 64):
        expect_error("冻结后源码变化：拒绝 refit",
                     lambda: run_all.run_refit(paths=paths, registry=registry, verbose=False),
                     run_all.FreezeError, "源码")

    def disk_full(*a, **k):
        raise OSError("合成：磁盘已满")
    with patched(run_all, "_persist_model", disk_full):
        expect_error("保存模型失败：refit 停止，不记为模型失败",
                     lambda: run_all.run_refit(paths=paths, registry=registry, verbose=False),
                     OSError, "磁盘")
    check("保存失败后没有留下 refit 清单",
          not (paths.artifacts / "main" / "refit_manifest.json").exists())

    saved = (main_dir / "rf.json").read_text(encoding="utf-8")
    (main_dir / "rf.json").write_text(saved.replace('"C"', '"C"') + " ", encoding="utf-8")
    expect_error("冻结后选参记录被改：拒绝 refit",
                 lambda: run_all.run_refit(paths=paths, registry=registry, verbose=False),
                 run_all.FreezeError, "选参记录")
    (main_dir / "rf.json").write_text(saved, encoding="utf-8")

    # —— refit ——
    partial = {k: v for k, v in registry.items() if k != "ridge"}
    expect_error("应运行的模型未接入 refit 模块：直接停止",
                 lambda: run_all.run_refit(paths=paths, registry=partial, verbose=False),
                 run_all.FreezeError, "尚未接入")
    check("未接入时没有产出任何模型文件", not list((paths.artifacts / "main").glob("models/*.joblib")))

    def other_matrix(cfg, df, params, model):
        fitted = dummy_refit(cfg, df, params, model)
        if model == "ridge":
            fitted.design_sha256_ = "另一份矩阵"
        return fitted

    def no_matrix(cfg, df, params, model):
        fitted = dummy_refit(cfg, df, params, model)
        if model == "extended":
            del fitted.design_sha256_
        return fitted
    expect_error("重拟合后 ridge 与 extended 最终矩阵不一致：停止",
                 lambda: run_all.run_refit(paths=paths, registry={**registry, "ridge": other_matrix},
                                           verbose=False), run_all.FreezeError, "最终设计矩阵不一致")
    check("矩阵不一致时没有留下 refit 清单", not (paths.artifacts / "main" / "refit_manifest.json").exists())
    expect_error("extended 重拟合对象缺 design_sha256_：停止",
                 lambda: run_all.run_refit(paths=paths, registry={**registry, "extended": no_matrix},
                                           verbose=False), run_all.FreezeError, "缺少 design_sha256_")
    man = run_all.run_refit(paths=paths, registry=registry, verbose=False)
    st = man["main"]["models"]
    check("refit 清单记录 extended/ridge 的最终矩阵哈希",
          st["extended"]["design_sha256"] == st["ridge"]["design_sha256"] == "合成最终矩阵-main")
    check("refit：10 个成功、lasso 为冻结时登记的失败",
          sum(e["status"] == "ok" for e in st.values()) == 10 and st["lasso"].get("kind") == "frozen")

    # —— 打开 test 之前的拦截（全部应发生在读 test 之前）——
    mpath = paths.artifacts / "main" / "refit_manifest.json"
    man_text = mpath.read_text(encoding="utf-8")

    def with_manifest(edit, name, contains):
        m = json.loads(man_text)
        edit(m)
        mpath.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
        expect_error(name, evaluate, run_all.FreezeError, contains)
        mpath.write_text(man_text, encoding="utf-8")

    with_manifest(lambda m: m.update(config="keep_other"), "refit 清单配置身份不符", "属于")
    with_manifest(lambda m: m["models"]["ridge"].update(design_sha256="改过"),
                  "refit 清单中的最终矩阵哈希与模型对象不符", "design_sha256_")
    with_manifest(lambda m: m.update(source_sha256="0" * 64), "refit 时源码与当前不同", "源码")
    with patched(run_all, "source_sha256", lambda: "1" * 64):
        expect_error("当前源码与冻结时不同：拒绝评估", evaluate, run_all.FreezeError, "源码")
    with_manifest(lambda m: m["models"].update(rf={"status": "failed", "kind": "unregistered", "reason": "x"}),
                  "失败类型不是“冻结登记/拟合报错”", "失败类型")
    with_manifest(lambda m: [e.update(status="failed", kind="refit_error", reason="x")
                             for e in m["models"].values() if e["status"] == "ok"],
                  "八项主要比较无一可估计", "无一可估计")
    rf_file = paths.artifacts / "main" / "models" / "rf.joblib"
    original = rf_file.read_bytes()
    rf_file.write_bytes(original + b"x")
    expect_error("模型文件被改动", evaluate, run_all.FreezeError, "哈希")
    rf_file.write_bytes(b"not a model")
    with_manifest(lambda m: m["models"]["rf"].update(sha256=run_all.sha256_file(rf_file)),
                  "模型无法加载：在读 test 之前发现", "无法加载")
    rf_file.write_bytes(original)
    expect_error("模型名越界被拒", lambda: run_all.model_path(paths, "main", "../../x"),
                 run_all.FreezeError, "非法")
    plan_text = paths.plan.read_text(encoding="utf-8")
    paths.plan.write_text(plan_text.replace('"frozen_at"', '"frozen_at_x"'), encoding="utf-8")
    expect_error("方案在 refit 后被改", evaluate, run_all.FreezeError, "重新 refit")
    paths.plan.write_text(plan_text, encoding="utf-8")
    paths.test_hashes.write_text(registry_text.replace(registry_text[:8], "f" * 8, 1), encoding="utf-8")
    expect_error("冻结后 test 哈希登记被改：拒绝评估", evaluate, run_all.FreezeError, "test 哈希登记")
    paths.test_hashes.unlink()
    expect_error("冻结后 test 哈希登记被删：拒绝评估", evaluate, run_all.FreezeError, "缺少 test 哈希登记")
    paths.test_hashes.write_text(registry_text, encoding="utf-8")
    check("以上拒绝全部发生在读 test 之前（日志为空）", log_lines() == [])

    real_split = run_all.load_split_index()
    expect_error("误把 val 当 test：身份核验失败",
                 lambda: run_all.check_test_identity({"main": run_all.load_dev("main", "val")},
                                                     real_split, config.EXPECTED_TEST_ROWS),
                 run_all.DataContractError)

    # —— 正式路径 ——
    res = evaluate(n_boot=N_BOOT)
    files = {f.name for f in pub(paths).glob("*")}
    check("main：输出含成绩、比较、一致性、校准表与图",
          {"scores.csv", "primary.csv", "aux.csv", "consistency.csv", "model_status.csv", "run.json",
           "calibration_base.csv", "calibration_rf.csv", "calibration_gbdt.csv", "calibration.png"} <= files)
    cal = pd.read_csv(pub(paths) / "calibration_base.csv")
    check("test 校准用冻结的 val 边界，各档人数之和 = test 行数",
          np.allclose(cal["upper"].iloc[:-1], plan["configs"]["main"]["calibration_edges"]["base"])
          and cal["n"].sum() == paths.test_rows["main"])
    pm = res["main"]["primary"]
    check("main：lasso 相关比较记 failed，仍为 8 行、有调整区间",
          pm["status"].str.startswith("failed").sum() == 1 and len(pm) == 8 and "ci_adj_low" in pm)
    check("keep_other：只有 95% 区间", "ci_adj_low" not in res["keep_other"]["primary"])
    seq = [json.loads(x)["event"] for x in log_lines()]
    check("日志：run_start → 3×(intent, read_ok) → identity_ok → run_ok",
          seq == ["run_start"] + ["intent", "read_ok"] * 3 + ["identity_ok", "run_ok"], " → ".join(seq))
    reads = [json.loads(x) for x in log_lines() if json.loads(x)["event"] == "read_ok"]
    check("read_ok 记录的哈希等于冻结登记值",
          {r["config"]: r["sha256"] for r in reads} == plan["test_sha256"])
    first_run = published_run_id(paths)
    check("LATEST_RUN 与发布结果同一 run_id",
          json.loads((paths.output / "LATEST_RUN.json").read_text(encoding="utf-8"))["run_id"] == first_run)

    # —— 写盘与发布 ——
    with tempfile.TemporaryDirectory() as t2:
        f = Path(t2) / "x.csv"
        p_edge = np.array([1 - 4e-13, 0.1, 1e-300])
        try:
            back = run_all.archive_predictions(np.array([1, 2, 3]), p_edge, f)
            ok = np.array_equal(back["p"].to_numpy(), p_edge)
        except Exception:
            ok = False
        check("归档预测可无损往返（含 1−4e-13 这类边界值）", ok)
    orig_archive = run_all.archive_predictions

    def archive_fail(ids, p, path):
        if path.parent.parent.name == "keep_dup" and path.stem == "rf":
            raise OSError("合成：写预测失败")
        return orig_archive(ids, p, path)
    with patched(run_all, "archive_predictions", archive_fail):
        expect_error("写测试预测失败：整批停止", evaluate, OSError, "写预测")
    check("写盘失败后发布指针未变", published_run_id(paths) == first_run)

    def publish_fail(*a, **k):
        raise OSError("合成：发布失败")
    with patched(run_all, "publish_run", publish_fail):
        expect_error("发布指针切换失败：整批失败", evaluate, OSError, "发布")
    check("发布失败后发布指针未变", published_run_id(paths) == first_run)
    partial_res = run_all.run_evaluate(configs=["main"], allow_test=True, purpose="自检-单配置",
                                       paths=paths, n_boot=50, verbose=False)
    last = json.loads(log_lines()[-1])
    check("只跑 main：完成但不发布", "main" in partial_res and last["event"] == "run_ok"
          and last["published"] is False and published_run_id(paths) == first_run)

    # —— 失败批次不覆盖上次完整快照 ——
    orig_eval = run_all.evaluate_predictions

    def fail_on_keep_dup(cfg, *a, **k):
        if cfg == "keep_dup":
            raise RuntimeError("合成：keep_dup 评估中途失败")
        return orig_eval(cfg, *a, **k)
    with patched(run_all, "evaluate_predictions", fail_on_keep_dup):
        expect_error("main 已算完、keep_dup 中途失败：整批失败", evaluate, RuntimeError, "中途")
    check("中途失败未覆盖上次发布的 main 结果",
          published_run_id(paths) == first_run)
    check("中途失败批次的诊断保留在 runs/<run_id>/（未标记 COMPLETE）",
          any((d / "main" / "scores.csv").exists() and not (d / "COMPLETE").exists()
              for d in (paths.output / "runs").iterdir()))
    # —— test 文件内容被改：哈希核对在解析前拦下 ——
    tmain = paths.restricted / "test_main.csv"
    tmain_bytes = tmain.read_bytes()
    head, first, rest = tmain_bytes.split(b"\n", 2)
    flipped = first[:-5] + b"True" if first.endswith(b"False") else first[:-4] + b"False"
    tmain.write_bytes(head + b"\n" + flipped + b"\n" + rest)
    expect_error("test 改动一个标签：哈希不符、整批失败", evaluate, run_all.DataContractError, "哈希")
    last2 = [json.loads(x) for x in log_lines()][-2:]
    check("日志末尾 read_failed（哈希）→ run_failed",
          [e["event"] for e in last2] == ["read_failed", "run_failed"] and "哈希" in last2[0]["error"])
    check("哈希失败未覆盖上次发布的结果", published_run_id(paths) == first_run)
    tmain.write_bytes(tmain_bytes)

    # 以下两项绕过哈希核对，单独检验后备的身份核验与解析失败处理
    no_hash = patched(run_all, "check_test_hash", lambda *a, **k: None)
    shutil.copy(config.DEV_DIR / "main" / "val.csv", paths.restricted / "test_keep_dup.csv")
    with no_hash:
        expect_error("test 文件放错（身份不符）：整批失败", evaluate, run_all.DataContractError)
    tail = [json.loads(x)["event"] for x in log_lines()][-2:]
    check("日志末尾 identity_failed → run_failed", tail == ["identity_failed", "run_failed"], " → ".join(tail))
    (paths.restricted / "test_keep_dup.csv").write_text("broken\n1\n", encoding="utf-8")
    with patched(run_all, "check_test_hash", lambda *a, **k: None):
        expect_error("test 文件损坏：整批失败", evaluate, run_all.DataContractError)
    expect_error("test 文件损坏（不绕过）：哈希先拦下", evaluate, run_all.DataContractError, "哈希")
    tail = [json.loads(x)["event"] for x in log_lines()][-3:]
    check("日志末尾 intent → read_failed → run_failed", tail == ["intent", "read_failed", "run_failed"],
          " → ".join(tail))
    now_run = published_run_id(paths)
    check("失败批次未覆盖上次完整发布的结果", now_run == first_run)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    uninstall = _install_spy()
    try:
        section_data()
        section_predictions()
        section_bootstrap()
        section_outputs()
        section_trees()
        with tempfile.TemporaryDirectory() as tmp:
            section_registry(Path(tmp))
            section_module_selftests()
            section_dev(Path(tmp))
            section_freeze_and_eval(Path(tmp))
        print("\n11. 真实受限目录")
        try:
            run_all.main(["--stage", "evaluate"])
            check("CLI evaluate 无 --allow-test 退出", False)
        except SystemExit as e:
            check("CLI evaluate 无 --allow-test 退出", "--allow-test" in str(e.code), str(e.code)[:40])
    finally:
        uninstall()
    check("整个自检对真实 data/restricted 的访问次数为 0", not _restricted_hits,
          f"{len(_restricted_hits)} 次" if _restricted_hits else "")
    n_fail = sum(not ok for _, ok, _ in _results)
    print(f"\n共 {len(_results)} 项，失败 {n_fail} 项")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
