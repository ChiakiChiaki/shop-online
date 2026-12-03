# -*- coding: utf-8 -*-
"""B：无惩罚 Logistic 回归、似然比检验与概率曲线工具。

本模块只接收已经编码好的设计矩阵（``src/features.py`` 的输出），
不读取任何数据文件，也不接触 test。规则见手册 3.1、3.2、5.1：

- background/base/quad/extended 均为无惩罚极大似然；
- 统一迭代上限与容差；调整迭代上限只为收敛，不作为验证搜索；
- 样本内 LR 检验：quad vs base、extended vs quad，同一 train+val 样本；
- LR 检验报告原始 p 值与两项 Holm 调整值；
- 概率曲线用 delta 方法给出给定模型下的点位区间，不解释为因果效果。

拟合失败（不收敛、矩阵秩不足、标准误非有限）保留记录，不静默修补。
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import chi2, norm
from statsmodels.stats.multitest import multipletests

try:  # 包内导入：D 的入口按 src.models.logistic 导入
    from ..features import (
        columns_sha256 as _columns_sha256,
        design_sha256 as _design_sha256,
        fit_features as _fit_features,
        transform as _transform,
    )
except ImportError:  # 直接把 src 放到 sys.path 时
    from features import (
        columns_sha256 as _columns_sha256,
        design_sha256 as _design_sha256,
        fit_features as _fit_features,
        transform as _transform,
    )

MAXITER = 200
TOL = 1e-8
RETRY_MAXITER = 500
REFIT_METHOD = "newton"
INTERCEPT_COLUMN = "Intercept"

# refit() 只负责 B 的四个无惩罚 Logistic；C/D 的模型由各自模块负责。
REFIT_MODELS = ("background", "base", "quad", "extended")


class LogisticRefitError(RuntimeError):
    """refit() 失败时抛出；诊断信息同时放在 message 和 diagnostics 里。"""

    def __init__(self, message: str, diagnostics: Optional[Dict[str, object]] = None):
        super().__init__(message)
        self.diagnostics = dict(diagnostics or {})


@dataclass
class LogisticFit:
    """一次 Logistic 拟合的结果与诊断信息。"""

    design: str
    result: Optional[object]
    converged: bool
    retried: bool
    error: str
    warnings: List[str]
    rank: int
    n_columns: int
    full_rank: bool
    condition_number: float
    fit_seconds: float

    @property
    def ok(self) -> bool:
        return self.result is not None and self.converged

    @property
    def n_obs(self) -> int:
        if self.result is None:
            return 0
        return int(self.result.nobs)

    @property
    def max_abs_coef(self) -> float:
        if self.result is None:
            return float("nan")
        return float(np.max(np.abs(np.asarray(self.result.params))))

    @property
    def min_max_bse(self) -> Tuple[float, float]:
        if self.result is None:
            return (float("nan"), float("nan"))
        bse = np.asarray(self.result.bse)
        return (float(np.min(bse)), float(np.max(bse)))

    def diagnostics(self) -> Dict[str, object]:
        res = self.result
        row: Dict[str, object] = {
            "design": self.design,
            "converged": self.converged,
            "retried": self.retried,
            "error": self.error,
            "rank": self.rank,
            "n_columns": self.n_columns,
            "full_rank": self.full_rank,
            "condition_number": self.condition_number,
            "fit_seconds": self.fit_seconds,
            "n_warnings": len(self.warnings),
            "warnings": " | ".join(self.warnings[:5]),
            "n_obs": self.n_obs,
            "max_abs_coef": self.max_abs_coef,
        }
        if res is not None:
            retvals = res.mle_retvals or {}
            gradient = retvals.get("gradient", retvals.get("gopt"))
            if gradient is None:
                try:
                    gradient = res.model.score(
                        np.asarray(res.params, dtype=float)
                    )
                except Exception:
                    gradient = None
            max_abs_gradient = (
                float(np.max(np.abs(np.asarray(gradient, dtype=float))))
                if gradient is not None
                else float("nan")
            )
            row.update(
                {
                    "llf": float(res.llf),
                    "aic": float(res.aic),
                    "bic": float(res.bic),
                    "min_bse": self.min_max_bse[0],
                    "max_bse": self.min_max_bse[1],
                    "iterations": int(retvals.get("iterations", -1)),
                    "max_abs_gradient": max_abs_gradient,
                }
            )
        else:
            row.update(
                {
                    "llf": float("nan"),
                    "aic": float("nan"),
                    "bic": float("nan"),
                    "min_bse": float("nan"),
                    "max_bse": float("nan"),
                    "iterations": -1,
                    "max_abs_gradient": float("nan"),
                }
            )
        return row


def _is_converged(result: object) -> bool:
    if result is None:
        return False
    retvals = getattr(result, "mle_retvals", None) or {}
    params = np.asarray(result.params, dtype=float)
    bse = np.asarray(result.bse, dtype=float)
    return bool(
        retvals.get("converged", False)
        and np.isfinite(params).all()
        and np.isfinite(bse).all()
    )


def fit_logistic(
    X: pd.DataFrame,
    y: Sequence[int],
    design: str = "",
    maxiter: int = MAXITER,
    tol: float = TOL,
    retry_maxiter: int = RETRY_MAXITER,
) -> LogisticFit:
    """无惩罚 Logistic 极大似然拟合。

    ``X`` 必须已包含名为 ``Intercept`` 的截距列；本函数不添加截距，
    以免在 C 的正则化流程里把截距误当成受惩罚特征。迭代上限由调用方
    传入；若未收敛，仅把上限提高到 ``retry_maxiter`` 重试一次，并记录
    ``retried=True``。仍不收敛则保留失败记录。验证阶段与 refit 阶段
    使用同一套重试规则（``RETRY_MAXITER``）。
    """
    if INTERCEPT_COLUMN not in X.columns:
        raise ValueError("X 必须包含显式截距列 'Intercept'")
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X 必须是 pandas DataFrame，以保留列名")
    if int(maxiter) <= 0 or int(retry_maxiter) <= 0:
        raise ValueError("maxiter 与 retry_maxiter 必须为正整数")
    if float(tol) <= 0:
        raise ValueError("tol 必须为正数")
    X = X.astype(float)
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("X 含非有限数值")
    y_array = np.asarray(y, dtype=int)
    if len(y_array) != len(X):
        raise ValueError("X 与 y 行数不一致")
    if not set(np.unique(y_array)).issubset({0, 1}):
        raise ValueError("y 必须是 0/1 标签")

    all_warnings: List[str] = []
    error = ""
    result = None
    retried = False
    start = time.time()

    attempts = [(int(maxiter), False), (int(retry_maxiter), True)]
    for attempt_maxiter, is_retry in attempts:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = sm.Logit(y_array, X)
                candidate = model.fit(
                    method=REFIT_METHOD,
                    maxiter=int(attempt_maxiter),
                    tol=float(tol),
                    disp=0,
                )
            all_warnings.extend(str(w.message) for w in caught)
            result = candidate
            if is_retry:
                retried = True
            if _is_converged(candidate):
                error = ""
                break
            # 未收敛：若这是第一次，继续用更高上限重试。
            if not is_retry:
                retried = True
                continue
            error = "达到迭代上限仍未收敛"
        except Exception as exc:  # PerfectSeparationError / LinAlgError 等
            error = f"{type(exc).__name__}: {exc}"
            result = None
            if not is_retry:
                retried = True
                continue
            break

    elapsed = time.time() - start
    values = X.to_numpy(dtype=float)
    rank = int(np.linalg.matrix_rank(values))
    n_columns = int(values.shape[1])
    try:
        condition_number = float(np.linalg.cond(values))
    except np.linalg.LinAlgError:
        condition_number = float("inf")

    converged = _is_converged(result)
    if result is None and not error:
        error = "拟合未产生结果"

    return LogisticFit(
        design=design,
        result=result,
        converged=bool(converged),
        retried=bool(retried),
        error=error,
        warnings=all_warnings,
        rank=rank,
        n_columns=n_columns,
        full_rank=bool(rank == n_columns),
        condition_number=condition_number,
        fit_seconds=float(elapsed),
    )


def predict_proba(
    fit: LogisticFit, X: pd.DataFrame, clip: bool = True
) -> np.ndarray:
    """用已拟合模型预测购买概率；列顺序按模型训练时对齐。"""
    if fit.result is None:
        raise RuntimeError(f"模型 {fit.design} 没有可用拟合结果")
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X 必须是 pandas DataFrame")
    expected = list(fit.result.model.exog_names)
    missing = [c for c in expected if c not in X.columns]
    if missing:
        raise KeyError(f"预测矩阵缺少列：{missing}")
    X_aligned = X.loc[:, expected].astype(float)
    p = np.asarray(fit.result.predict(X_aligned), dtype=float)
    if not np.isfinite(p).all():
        raise ValueError("预测概率出现非有限值")
    if clip:
        p = np.clip(p, 1e-15, 1.0 - 1e-15)
    return p


LR_OK = "ok"
LR_NOT_ESTIMABLE = "不可估计"
# 嵌套成立时 llf_full >= llf_reduced；统计量低于此值视为拟合有问题，不截断为 0。
LR_NEGATIVE_TOL = -1e-6


def _lr_precondition_failure(
    full_fit: LogisticFit, reduced_fit: LogisticFit
) -> Optional[str]:
    """核对手册 3.1 的 LR 检验前提；全部满足返回 None，否则返回原因。

    前提：两者都有结果、正常收敛且满秩；reduced 的列是 full 的列子集；
    同一样本（行数、行标签、因变量逐项相同）；同一编码（共同列在同一行
    顺序下数值逐项相同）；full 比 reduced 多出参数。
    """
    for name, fit in (("full", full_fit), ("reduced", reduced_fit)):
        if fit.result is None:
            return f"{name} 模型没有拟合结果（{fit.error or '无结果'}）"
        if not fit.converged:
            return f"{name} 模型未正常收敛（{fit.error or 'converged=False'}）"
        if not fit.full_rank:
            return f"{name} 模型设计矩阵秩不足（rank={fit.rank}/{fit.n_columns}）"

    full_model, reduced_model = full_fit.result.model, reduced_fit.result.model
    full_names = list(full_model.exog_names)
    reduced_names = list(reduced_model.exog_names)
    extra = [c for c in reduced_names if c not in full_names]
    if extra:
        return f"reduced 模型有 full 模型没有的列：{extra}"
    if len(full_names) - len(reduced_names) <= 0:
        return "full 模型没有比 reduced 多出参数"

    full_exog = np.asarray(full_model.exog, dtype=float)
    reduced_exog = np.asarray(reduced_model.exog, dtype=float)
    if full_exog.shape[0] != reduced_exog.shape[0]:
        return (
            f"两个模型的样本量不同（{full_exog.shape[0]} vs "
            f"{reduced_exog.shape[0]}）"
        )
    full_rows = getattr(full_model.data, "row_labels", None)
    reduced_rows = getattr(reduced_model.data, "row_labels", None)
    if full_rows is not None and reduced_rows is not None and not np.array_equal(
        np.asarray(full_rows), np.asarray(reduced_rows)
    ):
        return "两个模型的行标签或行顺序不同"
    if not np.array_equal(
        np.asarray(full_model.endog, dtype=float),
        np.asarray(reduced_model.endog, dtype=float),
    ):
        return "两个模型的因变量不一致"
    index = [full_names.index(c) for c in reduced_names]
    common_full = full_exog[:, index]
    if not np.array_equal(common_full, reduced_exog):
        bad = [
            reduced_names[j]
            for j in range(len(reduced_names))
            if not np.array_equal(common_full[:, j], reduced_exog[:, j])
        ]
        return f"共同列在同一行顺序下数值不同（不是同一编码）：{bad}"
    return None


def lr_test(full_fit: LogisticFit, reduced_fit: LogisticFit) -> Dict[str, object]:
    """两个嵌套模型的似然比检验：full 相对 reduced。

    先按手册 3.1 核对前提（见 ``_lr_precondition_failure``）。不满足时不
    计算 p 值：返回 ``status="不可估计"`` 和 ``reason``，``lr_stat``、
    ``p_value_raw`` 为 NaN（``holm_adjust`` 原样保留 NaN），由调用处记录。
    满足时 ``status="ok"``。
    """
    n_obs = int(full_fit.result.nobs) if full_fit.result is not None else 0
    reason = _lr_precondition_failure(full_fit, reduced_fit)
    df = (
        int(full_fit.n_columns - reduced_fit.n_columns)
        if reason is None
        else None
    )
    if reason is None:
        # statsmodels 的 LogitResults 没有 compare_lr_test（GLMResults 才有），
        # 这里直接按定义计算：2*(llf_full - llf_reduced)，自由度取新增参数个数。
        lr_stat = 2.0 * (
            float(full_fit.result.llf) - float(reduced_fit.result.llf)
        )
        if not np.isfinite(lr_stat):
            reason = "似然比统计量不是有限值"
        elif lr_stat < LR_NEGATIVE_TOL:
            reason = (
                f"full 模型的对数似然低于 reduced（LR={lr_stat:.3g}），"
                "嵌套模型不应出现，拟合可能有问题"
            )
    if reason is not None:
        return {
            "status": LR_NOT_ESTIMABLE,
            "reason": reason,
            "lr_stat": float("nan"),
            "df": df,
            "p_value_raw": float("nan"),
            "n_obs": n_obs,
        }
    p_value = float(chi2.sf(max(lr_stat, 0.0), df))
    return {
        "status": LR_OK,
        "reason": "",
        "lr_stat": float(lr_stat),
        "df": int(df),
        "p_value_raw": p_value,
        "n_obs": n_obs,
    }


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm 逐步法调整 p 值；NaN 原样保留。"""
    arr = np.asarray(p_values, dtype=float)
    if arr.size == 0:
        return []
    adjusted = arr.copy()
    valid = np.isfinite(arr)
    if valid.any():
        _, p_adj, _, _ = multipletests(arr[valid], method="holm")
        adjusted[valid] = p_adj
    return [float(x) for x in adjusted]


def coefficient_table(
    fit: LogisticFit,
    config: str,
    fit_sample: str,
    model: str,
) -> pd.DataFrame:
    """整理系数、标准误、置信区间和优势比，便于写作核对。"""
    if fit.result is None:
        return pd.DataFrame(
            columns=[
                "config",
                "fit_sample",
                "model",
                "term",
                "coef",
                "std_err",
                "z",
                "p_value",
                "ci_low",
                "ci_high",
                "odds_ratio",
            ]
        )
    res = fit.result
    params = np.asarray(res.params, dtype=float)
    bse = np.asarray(res.bse, dtype=float)
    zvalues = np.asarray(res.tvalues, dtype=float)
    pvalues = np.asarray(res.pvalues, dtype=float)
    ci = np.asarray(res.conf_int(), dtype=float)
    terms = list(res.model.exog_names)
    return pd.DataFrame(
        {
            "config": config,
            "fit_sample": fit_sample,
            "model": model,
            "term": terms,
            "coef": params,
            "std_err": bse,
            "z": zvalues,
            "p_value": pvalues,
            "ci_low": ci[:, 0],
            "ci_high": ci[:, 1],
            "odds_ratio": np.exp(params),
        }
    )


def _align_matrix(fit: LogisticFit, X: pd.DataFrame) -> pd.DataFrame:
    expected = list(fit.result.model.exog_names)
    missing = [c for c in expected if c not in X.columns]
    if missing:
        raise KeyError(f"设计矩阵缺少列：{missing}")
    return X.loc[:, expected].astype(float)


def delta_method_ci(
    fit: LogisticFit, X: pd.DataFrame, alpha: float = 0.05
) -> pd.DataFrame:
    """给定模型下的点位不确定性（delta 方法）。

    在 log-odds 尺度上计算 ``X @ beta`` 的标准误，再用正态近似得到
    区间，最后经 logistic 变换回到概率尺度。它不是因果效果，也不是
    整条曲线的同时置信带。
    """
    if fit.result is None:
        raise RuntimeError("模型没有可用拟合结果")
    X_aligned = _align_matrix(fit, X)
    beta = np.asarray(fit.result.params, dtype=float)
    cov = np.asarray(fit.result.cov_params(), dtype=float)
    if not np.isfinite(cov).all():
        raise ValueError("协方差矩阵含非有限值，无法计算区间")
    values = X_aligned.to_numpy(dtype=float)
    eta = values @ beta
    variance = np.einsum("ij,jk,ik->i", values, cov, values)
    se_eta = np.sqrt(np.clip(variance, 0.0, None))
    z = float(norm.ppf(1.0 - alpha / 2.0))
    p = expit(eta)
    return pd.DataFrame(
        {
            "eta": eta,
            "se_eta": se_eta,
            "p": p,
            "ci_low": expit(eta - z * se_eta),
            "ci_high": expit(eta + z * se_eta),
        },
        index=X_aligned.index,
    )


class RefittedLogisticModel:
    """冻结重拟合后的 B 类 Logistic 模型（train+val 拟合）。

    只保存特征状态、系数和诊断，不保存 statsmodels 的完整训练矩阵；
    joblib 文件小，且不依赖 statsmodels 的 results 对象。`predict_proba(X)`
    不会在 X 上重新学习任何特征参数，只做 transform → 加截距 → 线性预测。
    """

    def __init__(
        self,
        config: str,
        model: str,
        params: Dict[str, object],
        fixed_params: Dict[str, object],
        fitted_features: object,
        exog_names: Sequence[str],
        coef: Sequence[float],
        diagnostics: Dict[str, object],
        n_train_val: int,
        design_sha256_: Optional[str] = None,
        columns_sha256_: Optional[str] = None,
        feature_source: str = "features.py",
    ) -> None:
        self.config = str(config)
        self.model = str(model)
        self.params = dict(params)
        self.fixed_params = dict(fixed_params)
        self.fitted_features = fitted_features
        self.exog_names = list(exog_names)
        self.coef = np.asarray(coef, dtype=float)
        self.diagnostics = dict(diagnostics)
        self.n_train_val = int(n_train_val)
        self.design_sha256_ = design_sha256_
        self.columns_sha256_ = columns_sha256_
        self.feature_source = str(feature_source)
        self.fit_sample = "train+val"
        self.converged = True
        self.retried = bool(self.diagnostics.get("retried", False))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """返回 n×2 数组；第 2 列是购买概率。

        X 是 test 去掉 id/group_id/Revenue 后的原始列；这里仍会防御性地
        丢弃这三列。特征变换全部使用对象内部保存的 train+val 拟合状态。
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError("predict_proba 需要带列名的 pandas DataFrame")
        if not np.isfinite(self.coef).all():
            raise RuntimeError("模型系数含非有限值，不能预测")
        drop = [c for c in ("id", "group_id", "Revenue") if c in X.columns]
        if drop:
            X = X.drop(columns=drop)
        design = _transform(
            X, self.fitted_features, self.model, include_intercept=True
        )
        missing = [c for c in self.exog_names if c not in design.columns]
        if missing:
            raise KeyError(f"预测设计矩阵缺少列：{missing}")
        values = design.loc[:, self.exog_names].to_numpy(dtype="float64")
        if not np.isfinite(values).all():
            raise ValueError("预测设计矩阵含非有限值")
        eta = values @ self.coef
        p = expit(eta)
        p = np.clip(p, 1e-15, 1.0 - 1e-15)
        return np.column_stack([1.0 - p, p])

    def __repr__(self) -> str:
        return (
            f"RefittedLogisticModel(config={self.config!r}, "
            f"model={self.model!r}, n_train_val={self.n_train_val}, "
            f"converged={self.converged})"
        )


def refit(
    cfg: str,
    train_val_df: pd.DataFrame,
    params: Dict[str, object],
    model: str,
) -> RefittedLogisticModel:
    """在 train+val 上从头拟合 B 的 background/base/quad/extended。

    这是 D 的冻结入口调用的正式重拟合接口。函数不读文件、不接触 test；
    train+val 由 D 传入。`maxiter`、`tol` 必须从 `params` 读取，不在函数内
    写死；`method` 和重试规则是模块常量，由源码哈希锁定。

    失败（不收敛、秩不足、无结果）直接抛 `LogisticRefitError`，异常信息
    和 `.diagnostics` 里带迭代次数、最大梯度、llf、条件数等诊断。成功时
    返回可 joblib 保存的 `RefittedLogisticModel`；extended 对象额外带
    `design_sha256_`（train+val 最终设计矩阵，无截距）。
    """
    if cfg not in ("main", "keep_dup", "keep_other"):
        raise ValueError(f"未知配置：{cfg}")
    if model not in REFIT_MODELS:
        raise ValueError(f"refit 只支持 {REFIT_MODELS}，收到 {model!r}")
    if not isinstance(train_val_df, pd.DataFrame):
        raise TypeError("train_val_df 必须是 pandas DataFrame")
    if not isinstance(params, dict):
        raise TypeError("params 必须是字典")
    missing_keys = [key for key in ("maxiter", "tol") if key not in params]
    if missing_keys:
        raise ValueError(f"params 缺少键：{missing_keys}")
    maxiter = int(params["maxiter"])
    tol = float(params["tol"])
    if maxiter <= 0 or tol <= 0:
        raise ValueError("params 的 maxiter 和 tol 必须为正数")
    if "Revenue" not in train_val_df.columns:
        raise KeyError("train_val_df 缺少 Revenue 列")
    y = train_val_df["Revenue"].astype(int).to_numpy()
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Revenue 必须是 0/1")
    if len(y) == 0 or y.min() == y.max():
        raise ValueError("train_val 的 Revenue 必须同时包含 0 和 1")

    fitted = _fit_features(train_val_df, config=cfg)
    X_fit = _transform(train_val_df, fitted, model, include_intercept=True)
    fit = fit_logistic(
        X_fit,
        y,
        design=model,
        maxiter=maxiter,
        tol=tol,
        retry_maxiter=RETRY_MAXITER,
    )
    diagnostics = fit.diagnostics()
    diagnostics.update(
        {
            "config": cfg,
            "model": model,
            "fit_sample": "train+val",
            "n_train_val": int(len(train_val_df)),
            "params": dict(params),
            "fixed_params": {
                "method": REFIT_METHOD,
                "retry_maxiter": RETRY_MAXITER,
            },
            "feature_source": "features.py",
        }
    )

    if fit.result is None or not fit.converged or not fit.full_rank:
        if fit.result is None:
            reason = fit.error or "拟合没有产生结果"
        elif not fit.converged:
            reason = fit.error or "未收敛"
        else:
            reason = "设计矩阵秩不足"
        message = (
            f"refit failed (cfg={cfg}, model={model}): {reason}; "
            f"converged={fit.converged}, rank={fit.rank}/{fit.n_columns}, "
            f"iterations={diagnostics.get('iterations')}, "
            f"max_abs_gradient={diagnostics.get('max_abs_gradient')}, "
            f"llf={diagnostics.get('llf')}, max_abs_coef={fit.max_abs_coef}, "
            f"n_warnings={len(fit.warnings)}"
        )
        raise LogisticRefitError(message, diagnostics)

    coef = np.asarray(fit.result.params, dtype=float)
    exog_names = list(fit.result.model.exog_names)
    X_hash = _transform(train_val_df, fitted, model, include_intercept=False)
    columns_sha = _columns_sha256(X_hash)
    design_sha = (
        _design_sha256(X_hash) if model == "extended" else None
    )
    return RefittedLogisticModel(
        config=cfg,
        model=model,
        params=dict(params),
        fixed_params={
            "method": REFIT_METHOD,
            "retry_maxiter": RETRY_MAXITER,
        },
        fitted_features=fitted,
        exog_names=exog_names,
        coef=coef,
        diagnostics=diagnostics,
        n_train_val=int(len(train_val_df)),
        design_sha256_=design_sha,
        columns_sha256_=columns_sha,
        feature_source="features.py",
    )
