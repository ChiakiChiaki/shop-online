# -*- coding: utf-8 -*-
"""PCA Logistic 与 Ridge/Lasso（C 实现）。规则见手册 1.2、3.3、3.4、5.1、5.2、6.2。

模型
----
pca_selected  六项 z 做 PCA，取前 k 个 PC＋背景＋q；k=1..6 按验证 log loss 选
pca_k3        固定 k=3（辅助比较：丢弃低方差方向的整体代价）
pca_k6        固定 k=6（实现一致性检查：应与 base 预测近似一致）
ridge         extended 同一矩阵，L2 收缩；C ∈ {0.001,…,100}
lasso         extended 同一矩阵，L1 收缩；C 同上

实现约定
--------
- 特征一律调用 B 的 ``features.fit_features`` / ``transform``：标准化、类别映射、
  PCA 都只在拟合集学习；不另写一套特征。
- PCA Logistic 是无惩罚极大似然，直接调用 B 的 ``logistic.fit_logistic``，
  迭代上限、容差、重试规则与 base 完全相同，保证 k=6 能与 base 对照。
- Ridge/Lasso 用 scikit-learn ``LogisticRegression``，``fit_intercept=True``
  （截距不惩罚，矩阵中不放截距列）。sklearn 的目标函数为
  ``C·Σ logloss + R(w)``，Ridge 的 ``R = ½‖w‖²``，Lasso 的 ``R = ‖w‖₁``；
  C 越小惩罚越强。Ridge 用 lbfgs，Lasso 用 saga（liblinear 会惩罚截距，不用）。
- 未收敛（出现 ConvergenceWarning、不收敛或秩不足）的候选记为失败，不静默修补。
- 选参：验证 log loss 最低；与最优差 ≤ 1e-6（十进制精确比较）视为同分，
  同分时 PCA 取较小 k，Ridge/Lasso 取较小 C（较强惩罚），再按网格顺序。
- ridge/lasso 的选参记录和重拟合对象都带 ``design_sha256``，须与 B 的
  extended 完全相同（同一份最终矩阵）。

模块契约（手册 6.2）
--------------------
    tune(cfg, train_df, val_df, model)        -> {"selected_params", "p_val", "diagnostics"}
    refit(cfg, train_val_df, params, model)   -> 可 joblib 保存、带 predict_proba 的对象
    grid(model)                               -> 预定候选参数（供冻结时核验）

开发阶段运行（只读 data/dev，不接触 test）：

    python -m src.models.pca_shrink --configs main keep_dup keep_other
    python -m src.models.pca_shrink --stability --configs main   # Lasso 选中频率
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import sklearn
import statsmodels
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

try:
    from .. import config
    from .. import eval as ev
    from .. import features
    from . import logistic
except ImportError:
    import config
    import eval as ev
    import features
    from models import logistic

MODELS = ("pca_selected", "pca_k3", "pca_k6", "ridge", "lasso")
PCA_MODELS = ("pca_selected", "pca_k3", "pca_k6")
SHRINK_MODELS = ("ridge", "lasso")

# 手册 5.1 的搜索网格
K_GRID = (1, 2, 3, 4, 5, 6)
FIXED_K = {"pca_k3": 3, "pca_k6": 6}
C_GRID = (0.001, 0.01, 0.1, 1, 10, 100)

# PCA Logistic 与 B 的无惩罚 Logistic 用同一套迭代设定（手册 5.1 末条）
LOGIT_PARAMS = {"maxiter": logistic.MAXITER, "tol": logistic.TOL}
LOGIT_FIXED = {"method": logistic.REFIT_METHOD, "retry_maxiter": logistic.RETRY_MAXITER}

SHRINK_FIXED = {
    "ridge": {"l1_ratio": 0.0, "solver": "lbfgs", "tol": 1e-8, "max_iter": 10000,
              "fit_intercept": True},
    "lasso": {"l1_ratio": 1.0, "solver": "saga", "tol": 1e-8, "max_iter": 100000,
              "fit_intercept": True, "random_state": config.SEED},
}
PENALTY_DEFINITION = {
    "ridge": "min C·Σ logloss + ½‖w‖²（截距不惩罚）",
    "lasso": "min C·Σ logloss + ‖w‖₁（截距不惩罚）",
}

TIE_TOL = Decimal("1e-6")
PRED_FLOAT_FORMAT = "%.17g"   # 与树模型相同：17 位有效数字无损往返
_DROP = ["id", "group_id", "Revenue"]

# Lasso 选中频率（手册 3.4）：train 内按组 Bootstrap 的次数与种子
STABILITY_B = 50
STABILITY_SEED = 20261117


class CModelError(RuntimeError):
    """候选或重拟合失败（不收敛、秩不足、出现收敛警告等）。"""


# ---------------------------------------------------------------------------
# 网格与选参
# ---------------------------------------------------------------------------

def grid(model: str) -> list[dict]:
    """预定候选参数；冻结时 D 用它核验入选参数在网格内。"""
    if model == "pca_selected":
        return [{"k": k, **LOGIT_PARAMS} for k in K_GRID]
    if model in FIXED_K:
        return [{"k": FIXED_K[model], **LOGIT_PARAMS}]
    if model in SHRINK_MODELS:
        return [{"C": c} for c in C_GRID]
    raise ValueError(f"未知模型 {model!r}；可选 {MODELS}")


def _strength_key(params: dict, order: int) -> tuple:
    """同分时的偏好：PCA 取较小 k；收缩取较小 C（较强惩罚）；再按网格顺序。"""
    if "k" in params:
        return (params["k"], order)
    return (params["C"], order)


def select(table: pd.DataFrame) -> int | None:
    """返回入选候选在 table 中的位置；全部失败时返回 None。"""
    ok = table[table["status"] == "ok"]
    if ok.empty:
        return None
    best_d = Decimal(repr(float(ok["val_log_loss"].min())))
    tied = ok[[Decimal(repr(float(v))) - best_d <= TIE_TOL for v in ok["val_log_loss"]]]
    keys = [(_strength_key(json.loads(r.params), r.order), i) for i, r in tied.iterrows()]
    return min(keys)[1]


# ---------------------------------------------------------------------------
# 单次拟合（开发与重拟合共用）
# ---------------------------------------------------------------------------

def _features_only(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in _DROP if c in df.columns])


def _labels(df: pd.DataFrame) -> np.ndarray:
    y = df["Revenue"].astype(int).to_numpy()
    if not set(np.unique(y)) <= {0, 1} or y.min() == y.max():
        raise ValueError("Revenue 必须是 0/1 且同时包含两类")
    return y


def fit_pca_logit(fitted: features.FittedFeatures, X_raw: pd.DataFrame, y, k: int,
                  params: dict) -> logistic.LogisticFit:
    """前 k 个 PC＋背景＋q 的无惩罚 Logistic；失败抛 CModelError。"""
    X = features.transform(X_raw, fitted, "pca", pca_k=k, include_intercept=True)
    fit = logistic.fit_logistic(X, y, design=f"pca_k{k}", maxiter=int(params["maxiter"]),
                                tol=float(params["tol"]), retry_maxiter=logistic.RETRY_MAXITER)
    if fit.result is None or not fit.converged or not fit.full_rank:
        reason = fit.error or ("未收敛" if not fit.converged else "设计矩阵秩不足")
        raise CModelError(f"k={k}: {reason}（rank={fit.rank}/{fit.n_columns}）")
    return fit


def fit_shrink(model: str, X: pd.DataFrame, y, C: float) -> LogisticRegression:
    """extended 矩阵上的 Ridge/Lasso；出现收敛警告即视为失败。"""
    est = LogisticRegression(C=float(C), **SHRINK_FIXED[model])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        est.fit(X.to_numpy(dtype="float64"), y)
    conv = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    if conv:
        raise CModelError(f"C={C}: 未收敛（{conv[0][:120]}）")
    if not (np.isfinite(est.coef_).all() and np.isfinite(est.intercept_).all()):
        raise CModelError(f"C={C}: 系数含非有限值")
    return est


def _shrink_proba(est: LogisticRegression, X: pd.DataFrame) -> np.ndarray:
    return est.predict_proba(X.to_numpy(dtype="float64"))[:, 1]


# ---------------------------------------------------------------------------
# 契约接口：tune
# ---------------------------------------------------------------------------

def tune(cfg: str, train_df: pd.DataFrame, val_df: pd.DataFrame, model: str) -> dict:
    """在 train 上拟合每个候选，在 val 上评分并按规则选参。"""
    if model not in MODELS:
        raise ValueError(f"未知模型 {model!r}")
    y_tr, y_va = _labels(train_df), val_df["Revenue"].astype(int).to_numpy()
    X_tr_raw, X_va_raw = _features_only(train_df), _features_only(val_df)
    fitted = features.fit_features(X_tr_raw, config=cfg)   # 只在 train 学习

    design = "pca" if model in PCA_MODELS else "extended"
    X_tr = X_va = None
    if design == "extended":
        X_tr = features.transform(X_tr_raw, fitted, "extended")
        X_va = features.transform(X_va_raw, fitted, "extended")

    rows, preds, extra = [], {}, {}
    for order, params in enumerate(grid(model)):
        t0 = time.perf_counter()
        row = {"config": cfg, "model": model, "order": order,
               "params": json.dumps(params, sort_keys=True)}
        try:
            if design == "pca":
                k = params["k"]
                fit = fit_pca_logit(fitted, X_tr_raw, y_tr, k, params)
                X_va_k = features.transform(X_va_raw, fitted, "pca", pca_k=k, include_intercept=True)
                p = logistic.predict_proba(fit, X_va_k)
                cols = features.design_columns(fitted, "pca", pca_k=k)
                row.update(retried=fit.retried, n_warnings=len(fit.warnings))
            else:
                est = fit_shrink(model, X_tr, y_tr, params["C"])
                p = _shrink_proba(est, X_va)
                cols = list(X_tr.columns)
                row.update(n_iter=int(est.n_iter_.max()), n_nonzero=int((est.coef_ != 0).sum()))
            preds[order], extra[order] = p, cols
            row.update(status="ok", val_log_loss=ev.log_loss(y_va, p),
                       val_auc=ev.roc_auc(y_va, p), val_ap=ev.average_precision(y_va, p),
                       n_features=len(cols))
        except Exception as e:  # 失败保留记录，不静默丢弃
            row.update(status=f"failed: {type(e).__name__}: {e}", val_log_loss=np.nan)
        row["fit_seconds"] = round(time.perf_counter() - t0, 3)
        rows.append(row)

    table = pd.DataFrame(rows)
    table["selected"] = False
    pos = select(table)
    diagnostics = {
        "table": table,
        "fixed_params": LOGIT_FIXED if design == "pca" else SHRINK_FIXED[model],
        "library": ({"statsmodels": statsmodels.__version__} if design == "pca"
                    else {"sklearn": sklearn.__version__}),
        "n_candidates": len(table),
        "n_failed": int((table["status"] != "ok").sum()),
        "total_seconds": float(table["fit_seconds"].sum()),
        "pca_explained_variance_ratio": list(fitted.pca_explained_variance_ratio),
        "pca_loadings": pd.DataFrame(fitted.pca.components_.T, index=features.Z_COLUMNS,
                                     columns=[f"PC{i + 1}" for i in range(fitted.pca_n_components)]),
        "design_sha256": features.design_sha256(X_tr) if design == "extended" else None,
    }
    if pos is None:
        diagnostics.update(columns=None, columns_sha256=None)
        return {"selected_params": None, "p_val": None, "diagnostics": diagnostics}
    table.loc[pos, "selected"] = True
    order = int(table.loc[pos, "order"])
    cols = extra[order]
    diagnostics.update(columns=cols, columns_sha256=features.columns_sha256(pd.DataFrame(columns=cols)))
    return {
        "selected_params": json.loads(table.loc[pos, "params"]),
        "p_val": pd.DataFrame({"id": val_df["id"].to_numpy(), "p": preds[order]}),
        "diagnostics": diagnostics,
    }


# ---------------------------------------------------------------------------
# 契约接口：refit
# ---------------------------------------------------------------------------

class RefittedCModel:
    """train+val 重拟合后的 C 类模型；predict_proba 只做 transform → 线性预测。"""

    def __init__(self, config_name: str, model: str, params: dict, fitted_features,
                 columns, coef, intercept: float, fixed_params: dict, diagnostics: dict,
                 n_train_val: int, design_sha256_: str | None, columns_sha256_: str):
        self.config = config_name
        self.model = model
        self.params = dict(params)
        self.fitted_features = fitted_features
        self.columns = list(columns)
        self.coef = np.asarray(coef, dtype=float)
        self.intercept = float(intercept)
        self.fixed_params = dict(fixed_params)
        self.diagnostics = dict(diagnostics)
        self.n_train_val = int(n_train_val)
        self.design_sha256_ = design_sha256_
        self.columns_sha256_ = columns_sha256_
        self.feature_source = "features.py"
        self.fit_sample = "train+val"

    def _design(self, X: pd.DataFrame) -> pd.DataFrame:
        X = _features_only(X)
        if self.model in PCA_MODELS:
            return features.transform(X, self.fitted_features, "pca", pca_k=self.params["k"])
        return features.transform(X, self.fitted_features, "extended")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("predict_proba 需要带列名的 pandas DataFrame")
        D = self._design(X)
        if list(D.columns) != self.columns:
            raise ValueError("预测设计矩阵的列与重拟合时不一致")
        values = D.to_numpy(dtype="float64")
        if not np.isfinite(values).all():
            raise ValueError("预测设计矩阵含非有限值")
        p = expit(values @ self.coef + self.intercept)
        p = np.clip(p, 1e-15, 1.0 - 1e-15)
        return np.column_stack([1.0 - p, p])

    def __repr__(self) -> str:
        return (f"RefittedCModel(config={self.config!r}, model={self.model!r}, "
                f"params={self.params}, n_train_val={self.n_train_val})")


def refit(cfg: str, train_val_df: pd.DataFrame, params: dict, model: str) -> RefittedCModel:
    """在 train+val 上从头拟合（含特征变换与 PCA）。不接收 test、不读文件。

    参数只从 ``params`` 读取：PCA 为 {k, maxiter, tol}，Ridge/Lasso 为 {C}；
    参数须在预定网格内。失败直接抛 CModelError。
    """
    if cfg not in config.CONFIGS:
        raise ValueError(f"未知配置 {cfg!r}")
    if model not in MODELS:
        raise ValueError(f"refit 只支持 {MODELS}，收到 {model!r}")
    if not isinstance(params, dict) or params not in grid(model):
        raise ValueError(f"{cfg}/{model}: 参数 {params} 不在预定网格内")
    y = _labels(train_val_df)
    X_raw = _features_only(train_val_df)
    fitted = features.fit_features(X_raw, config=cfg)
    diagnostics = {"config": cfg, "model": model, "fit_sample": "train+val",
                   "n_train_val": len(train_val_df), "params": dict(params)}

    if model in PCA_MODELS:
        k = int(params["k"])
        fit = fit_pca_logit(fitted, X_raw, y, k, params)
        names = list(fit.result.model.exog_names)
        coef_s = pd.Series(np.asarray(fit.result.params, dtype=float), index=names)
        cols = features.design_columns(fitted, "pca", pca_k=k)
        coef, intercept = coef_s[cols].to_numpy(), float(coef_s[features.INTERCEPT_COLUMN])
        diagnostics.update(fit.diagnostics(), explained_variance_ratio=fitted.pca_explained_variance_ratio[:k])
        design_sha, fixed = None, LOGIT_FIXED
    else:
        X = features.transform(X_raw, fitted, "extended")
        est = fit_shrink(model, X, y, params["C"])
        cols = list(X.columns)
        coef, intercept = est.coef_.ravel(), float(est.intercept_[0])
        diagnostics.update(n_iter=int(est.n_iter_.max()), n_nonzero=int((coef != 0).sum()),
                           sklearn=sklearn.__version__)
        design_sha, fixed = features.design_sha256(X), SHRINK_FIXED[model]

    return RefittedCModel(cfg, model, params, fitted, cols, coef, intercept, fixed, diagnostics,
                          len(train_val_df), design_sha,
                          features.columns_sha256(pd.DataFrame(columns=cols)))


# ---------------------------------------------------------------------------
# Lasso 选中频率（手册 3.4）：train 内按组 Bootstrap，固定已选 C
# ---------------------------------------------------------------------------

def lasso_stability(cfg: str, train_df: pd.DataFrame, C: float, n_boot: int = STABILITY_B,
                    seed: int = STABILITY_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回 (按列汇总, 逐次明细)。每次重抽样都重新拟合特征变换。

    列按语义列名对齐。某次重抽样中下列列记为“不可估计”，不计入该列的分母：
    - 该次矩阵中不存在（如 TrafficType 水平被并入 rare）；
    - 在该次拟合集上为空、全 0 或常数（没有估计机会，不能算作“被惩罚压为 0”）；
    - 与其他列或截距完全共线（系数不可识别，选中与否取决于求解器）。
    """
    rng = np.random.default_rng(seed)
    groups = train_df["group_id"].to_numpy()
    uniq = np.unique(groups)
    index_by_group = pd.Series(np.arange(len(train_df))).groupby(groups).apply(np.asarray)
    runs, all_cols = [], []
    for b in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([index_by_group[g] for g in draw])
        boot = train_df.iloc[rows].reset_index(drop=True)
        rec = {"replicate": b, "n_rows": len(boot), "selected": {}, "degenerate": {}}
        try:
            fitted = features.fit_features(_features_only(boot), config=cfg)
            X = features.transform(_features_only(boot), fitted, "extended")
            est = fit_shrink("lasso", X, _labels(boot), C)
            _, degenerate = estimable_columns(X)
            nonzero = dict(zip(X.columns, (est.coef_.ravel() != 0)))
            rec.update(status="ok", degenerate=degenerate,
                       selected={c: bool(v) for c, v in nonzero.items() if c not in degenerate})
            all_cols += [c for c in X.columns if c not in all_cols]
        except Exception as e:
            rec.update(status=f"failed: {type(e).__name__}: {e}")
        runs.append(rec)
    ok = [r for r in runs if r["status"] == "ok"]
    summary = []
    for col in all_cols:
        est_n = sum(col in r["selected"] for r in ok)
        degen_n = sum(col in r["degenerate"] for r in ok)
        sel_n = sum(r["selected"].get(col, False) for r in ok)
        summary.append({"column": col, "n_estimable": est_n, "n_not_estimable": len(ok) - est_n,
                        "n_absent": len(ok) - est_n - degen_n, "n_degenerate": degen_n,
                        "n_selected": sel_n, "freq_selected": sel_n / est_n if est_n else np.nan})
    detail = pd.DataFrame([{"replicate": r["replicate"], "status": r["status"], "n_rows": r["n_rows"],
                            "n_selected": sum(r["selected"].values()),
                            "n_degenerate": len(r["degenerate"]),
                            "degenerate": "; ".join(f"{c}={why}" for c, why in r["degenerate"].items())}
                           for r in runs])
    return pd.DataFrame(summary), detail


def estimable_columns(X: pd.DataFrame) -> tuple[list[str], dict[str, str]]:
    """在拟合集矩阵上找出不可估计的列；返回 (可估计列, {不可估计列: 原因})。

    空列、全 0 列、常数列先排除；其余列连同截距做奇异值分解，落在零空间里
    （与其他列或截距完全线性相关）的列一并排除。容差与 numpy.matrix_rank 相同。
    """
    reasons: dict[str, str] = {}
    values = X.to_numpy(dtype="float64")
    for j, col in enumerate(X.columns):
        v = values[:, j]
        if v.size == 0:
            reasons[col] = "空列"
        elif not np.isfinite(v).all():
            reasons[col] = "含非有限值"
        elif np.ptp(v) == 0:
            reasons[col] = "全 0" if not v.any() else "常数列"
    keep = [c for c in X.columns if c not in reasons]
    if keep and len(X):
        A = np.column_stack([np.ones(len(X)), X[keep].to_numpy(dtype="float64")])
        _, s, vt = np.linalg.svd(A, full_matrices=False)
        tol = s.max() * max(A.shape) * np.finfo(float).eps
        null = vt[s <= tol]
        if len(null):
            involved = (np.abs(null[:, 1:]) > 1e-8).any(axis=0)
            for col, flag in zip(keep, involved):
                if flag:
                    reasons[col] = "与其他列或截距完全共线"
    return [c for c in X.columns if c not in reasons], reasons


def _synthetic_train(n_groups: int = 400, seed: int = 0) -> pd.DataFrame:
    """合成拟合集（不读任何数据文件）：商品页计数与时长恒定，
    管理类时长与计数完全相同（z 两列完全共线）。"""
    rng = np.random.default_rng(seed)
    n = n_groups
    admin = rng.integers(0, 8, n)
    info = rng.integers(0, 4, n)
    df = pd.DataFrame({
        "id": np.arange(n), "group_id": np.arange(n),
        "Administrative": admin, "Administrative_Duration": admin.astype(float),
        "Informational": info, "Informational_Duration": rng.gamma(1.0, 30.0, n) * (info > 0),
        "ProductRelated": 5, "ProductRelated_Duration": 100.0,
        "Month": rng.choice(["Mar", "May", "Nov", "Dec"], n),
        "Weekend": rng.random(n) < 0.25,
        "TrafficType": rng.choice([1, 2, 3], n),
        "VisitorType": rng.choice(["Returning_Visitor", "New_Visitor"], n, p=[0.8, 0.2]),
    })
    eta = -1.8 + 0.3 * admin - 0.4 * (df["Month"] == "Mar")
    df["Revenue"] = rng.random(n) < 1 / (1 + np.exp(-eta))
    return df


def selftest() -> None:
    """合成反例：无变异或完全共线的列不得计入 Lasso 选中频率的分母。"""
    summary, detail = lasso_stability("main", _synthetic_train(), C=1.0, n_boot=5, seed=1)
    s = summary.set_index("column")
    n_ok = int((detail["status"] == "ok").sum())
    assert n_ok == 5, detail
    must_drop = ["zero_product_duration", "z_ProductRelated", "z_ProductRelated_Duration", "t_sq",
                 "t_x_New", "z_Administrative", "z_Administrative_Duration"]
    for col in must_drop:
        assert s.loc[col, "n_estimable"] == 0, (col, s.loc[col].to_dict())
        assert s.loc[col, "n_degenerate"] == n_ok and np.isnan(s.loc[col, "freq_selected"]), col
    for col in ["Weekend_True", "z_Informational", "VisitorType_New_Visitor"]:
        assert s.loc[col, "n_estimable"] == n_ok and s.loc[col, "n_degenerate"] == 0, col
    # 列真正存在、可估计时照常计数；人为造一组 TrafficType 哑变量之和恒为 1 的完全共线
    X = pd.DataFrame({"a": [1.0, 0, 0, 1], "b": [0.0, 1, 1, 0], "c": [0.3, 0.1, 0.7, 0.2]})
    keep, why = estimable_columns(X)
    assert keep == ["c"] and set(why) == {"a", "b"}, (keep, why)
    print(f"[pca_shrink selftest] 通过：{len(must_drop)} 个无变异/共线列被排除出分母，"
          f"{n_ok} 次重抽样全部成功")


# ---------------------------------------------------------------------------
# 开发阶段命令行
# ---------------------------------------------------------------------------

SELECTION_RULE = {
    "pca_selected": "k=1..6 中验证 log loss 最低；与最优差 ≤ 1e-6（十进制精确比较）视为同分，同分取较小 k",
    "pca_k3": "固定 k=3，无搜索",
    "pca_k6": "固定 k=6，无搜索（与 base 的一致性检查）",
    "ridge": "C 网格中验证 log loss 最低；与最优差 ≤ 1e-6（十进制精确比较）视为同分，同分取较小 C（较强惩罚）",
    "lasso": "C 网格中验证 log loss 最低；与最优差 ≤ 1e-6（十进制精确比较）视为同分，同分取较小 C（较强惩罚）",
}


def selection_record(cfg: str, model: str, res: dict) -> dict:
    """选参记录（字段约定见 run_all 模块说明）。"""
    d = res["diagnostics"]
    candidates = []
    for r in d["table"].itertuples():
        c = {"params": json.loads(r.params), "status": r.status,
             "val_log_loss": None if pd.isna(r.val_log_loss) else float(r.val_log_loss),
             "selected": bool(r.selected)}
        if model == "lasso" and r.status == "ok":
            c["n_nonzero"] = int(r.n_nonzero)
        candidates.append(c)
    record = {
        "config": cfg, "model": model,
        "status": "ok" if res["p_val"] is not None else "failed",
        "params": res["selected_params"],
        "feature_source": "features.py",
        "columns": d.get("columns"),
        "columns_sha256": d.get("columns_sha256"),
        "selection": {"rule": SELECTION_RULE[model], "grid_size": d["n_candidates"],
                      "n_failed": d["n_failed"], "fixed_params": d["fixed_params"],
                      "candidates": candidates},
        "library": d["library"],
    }
    if model in SHRINK_MODELS:
        record["design_sha256"] = d["design_sha256"]
        record["selection"]["penalty"] = PENALTY_DEFINITION[model]
    if model in PCA_MODELS:
        record["pca_explained_variance_ratio"] = d["pca_explained_variance_ratio"]
    if res["p_val"] is None:
        record["reason"] = f"全部 {d['n_candidates']} 个候选失败"
    return record


def run_dev(configs, models=MODELS) -> dict:
    try:
        from .. import run_all
    except ImportError:
        import run_all
    out = {}
    for cfg in configs:
        train, val = run_all.load_dev(cfg, "train"), run_all.load_dev(cfg, "val")
        pred_dir = config.PREDS_DIR / "val" / cfg
        art_dir = config.ARTIFACTS_DIR / cfg / "pca_shrink"
        pred_dir.mkdir(parents=True, exist_ok=True)
        art_dir.mkdir(parents=True, exist_ok=True)
        for model in models:
            for old in (pred_dir / f"{model}.csv", pred_dir / f"{model}.json",
                        art_dir / f"tuning_{model}.csv"):
                old.unlink(missing_ok=True)
            res = tune(cfg, train, val, model)
            d = res["diagnostics"]
            d["table"].to_csv(art_dir / f"tuning_{model}.csv", index=False, encoding="utf-8")
            if model == "pca_selected":
                d["pca_loadings"].to_csv(art_dir / "pca_loadings_train.csv", encoding="utf-8")
            record = selection_record(cfg, model, res)
            if res["p_val"] is not None:
                res["p_val"].to_csv(pred_dir / f"{model}.csv", index=False, float_format=PRED_FLOAT_FORMAT)
                record["pred_sha256"] = run_all.sha256_file(pred_dir / f"{model}.csv")
            (pred_dir / f"{model}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            if res["p_val"] is None:
                print(f"[{cfg}/{model}] 全部候选失败，诊断见 {art_dir / f'tuning_{model}.csv'}")
            else:
                best = d["table"].loc[d["table"]["selected"]].iloc[0]
                print(f"[{cfg}/{model}] 选中 {res['selected_params']}  val log loss={best['val_log_loss']:.5f}"
                      f"  失败 {d['n_failed']}/{d['n_candidates']}")
            out[(cfg, model)] = res
    return out


def run_stability(configs) -> None:
    try:
        from .. import run_all
    except ImportError:
        import run_all
    for cfg in configs:
        rec = json.loads((config.PREDS_DIR / "val" / cfg / "lasso.json").read_text(encoding="utf-8"))
        if rec.get("status") != "ok":
            print(f"[{cfg}] lasso 无入选参数，跳过")
            continue
        C = rec["params"]["C"]
        summary, detail = lasso_stability(cfg, run_all.load_dev(cfg, "train"), C)
        art_dir = config.ARTIFACTS_DIR / cfg / "pca_shrink"
        art_dir.mkdir(parents=True, exist_ok=True)
        summary.to_csv(art_dir / "lasso_stability.csv", index=False, encoding="utf-8")
        detail.to_csv(art_dir / "lasso_stability_runs.csv", index=False, encoding="utf-8")
        n_ok = int((detail["status"] == "ok").sum())
        print(f"[{cfg}] Lasso 选中频率：C={C}，成功 {n_ok}/{len(detail)} 次 → {art_dir / 'lasso_stability.csv'}")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="PCA 与 Ridge/Lasso 开发阶段（只读 data/dev）")
    parser.add_argument("--configs", nargs="+", default=list(config.CONFIGS), choices=list(config.CONFIGS))
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--stability", action="store_true", help="只跑 Lasso 选中频率（需已有 lasso.json）")
    parser.add_argument("--selftest", action="store_true", help="只跑合成数据反例检查（不读数据文件）")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
    elif args.stability:
        run_stability(args.configs)
    else:
        run_dev(args.configs, args.models)


if __name__ == "__main__":
    main()
