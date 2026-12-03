# -*- coding: utf-8 -*-
"""可拟合特征变换（B 实现）。

规则见手册 2.3、3.1、6.1.1：

- 六项浏览指标先 log1p，再按拟合集标准化；
- zero_product_duration = 1(ProductRelated > 0 且 ProductRelated_Duration == 0)；
- 背景编码：Month、VisitorType、Weekend、TrafficType；
- TrafficType 只在拟合集按频数 < TRAFFIC_MIN_SHARE 合并为 __rare__；
- 未见类别映射到 __rare__ 或基线，不因验证/测试重建列；
- PCA 只在拟合集学习，k 由验证集选择；
- fit 与 transform 分离，transform 不得重新学习任何参数。

设计矩阵（DESIGN）的列定义
----------------------------
background : 截距 + b
base       : 截距 + b + q + 六项 z
quad       : base + t^2（派生列按拟合集标准化）
extended   : quad + t×New；keep_other 时再加 t×Other
pca        : 截距 + b + q + 前 k 个 PC
raw        : 背景编码 + q + 六项原始指标（树模型）

其中 b 是 Month、Weekend、TrafficType、VisitorType 的哑变量集合，
q 是零时长标识，z 是 log1p 后标准化的六项浏览指标，t 是其中的
ProductRelated_Duration（商品页时长）。

“截距”在实现中默认不加；B 的 Logistic 拟合时显式加名为 ``Intercept``
的列（无惩罚极大似然需要它）。C 的 Ridge/Lasso 使用 sklearn 时应保持
``fit_intercept=True``，不要把 ``Intercept`` 当成受惩罚的特征列。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

DESIGNS = ("background", "base", "quad", "extended", "pca", "raw")

FEATURE_COLUMNS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
]
BACKGROUND_COLUMNS = ["Month", "Weekend", "TrafficType", "VisitorType"]

DURATION_COLUMN = "ProductRelated_Duration"
PRODUCT_COUNT_COLUMN = "ProductRelated"
RARE_LABEL = "__rare__"
RARE_COLUMN = "TrafficType_rare"
ZERO_DURATION_COLUMN = "zero_product_duration"
INTERCEPT_COLUMN = "Intercept"

# 设计矩阵中使用的固定列名。
Z_COLUMNS = [f"z_{c}" for c in FEATURE_COLUMNS]
T_SQ_COLUMN = "t_sq"
T_NEW_COLUMN = "t_x_New"
T_OTHER_COLUMN = "t_x_Other"

DEFAULT_TRAFFIC_MIN_SHARE = 0.01
DEFAULT_PCA_COMPONENTS = 6


def _require_columns(df: pd.DataFrame, columns: Sequence[str], context: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"{context} 缺少列：{missing}")


def _clean_text(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip()


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return _clean_text(series).str.lower().isin(("true", "1", "yes"))


def _std_ddof0(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 1.0
    s = float(np.std(arr, ddof=0))
    return s if np.isfinite(s) and s > 0 else 1.0


def _mode_level(series: pd.Series) -> str:
    vc = _clean_text(series).value_counts()
    if vc.empty:
        raise ValueError("无法从空列确定基线水平")
    return str(vc.index[0])


def _traffic_label_columns(fitted: "FittedFeatures") -> List[str]:
    """TrafficType 哑变量列名，顺序固定。"""
    cols = []
    for level in fitted.traffic_retained:
        if level != fitted.traffic_baseline:
            cols.append(f"TrafficType_{level}")
    if fitted.traffic_has_rare:
        cols.append(RARE_COLUMN)
    return cols


@dataclass
class FittedFeatures:
    """在拟合集上学习到的全部变换参数。"""

    config: str
    n_fit: int
    scaler_mean: Dict[str, float]
    scaler_scale: Dict[str, float]
    derived_mean: Dict[str, float]
    derived_scale: Dict[str, float]
    month_levels: List[str]
    month_baseline: str
    visitor_levels: List[str]
    visitor_baseline: str
    traffic_retained: List[int]
    traffic_baseline: int
    traffic_rare_levels: List[int]
    traffic_has_rare: bool
    pca: PCA
    pca_n_components: int
    pca_explained_variance_ratio: List[float]
    traffic_min_share: float = DEFAULT_TRAFFIC_MIN_SHARE
    zero_duration_rule: str = (
        "1(ProductRelated > 0 且 ProductRelated_Duration == 0)"
    )
    unseen_policy: Dict[str, str] = field(
        default_factory=lambda: {
            "TrafficType": (
                "未见水平映射为 __rare__；拟合集没有稀有水平时 __rare__ 在拟合集"
                "是空列、系数不可估计，不建 TrafficType_rare 列，映射后各 "
                "TrafficType 哑变量取 0（编码与基线相同）"
            ),
            "Month": "未见水平映射为基线（所有哑变量取 0）",
            "VisitorType": "未见水平映射为基线（所有哑变量取 0）",
        }
    )

    @property
    def background_columns(self) -> List[str]:
        cols: List[str] = []
        for level in self.month_levels:
            if level != self.month_baseline:
                cols.append(f"Month_{level}")
        cols.append("Weekend_True")
        cols.extend(_traffic_label_columns(self))
        for level in self.visitor_levels:
            if level != self.visitor_baseline:
                cols.append(f"VisitorType_{level}")
        return cols

    @property
    def traffic_rare_estimable(self) -> bool:
        """拟合集中 __rare__ 是否有样本、能否单独估计（即是否建 rare 列）。"""
        return bool(self.traffic_has_rare)

    def traffic_unseen_handling(self) -> str:
        """未见 TrafficType 水平在本次拟合下的实际处理方式。"""
        if self.traffic_rare_estimable:
            return f"映射为 {RARE_LABEL}，由 {RARE_COLUMN} 列编码"
        return (
            f"映射为 {RARE_LABEL}，但拟合集无稀有水平、无 {RARE_COLUMN} 列可估计；"
            f"各 TrafficType 哑变量取 0，编码与基线 "
            f"TrafficType={self.traffic_baseline} 相同"
        )

    # 兼容原骨架 docstring 中约定的字段名，方便 C/D 直接读取。
    @property
    def rare_levels(self) -> List[int]:
        return list(self.traffic_rare_levels)

    @property
    def background_levels(self) -> Dict[str, List[object]]:
        return {
            "Month": list(self.month_levels),
            "Weekend": [False, True],
            "TrafficType": list(self.traffic_retained)
            + (["__rare__"] if self.traffic_has_rare else []),
            "VisitorType": list(self.visitor_levels),
        }

    @property
    def scaler(self) -> Dict[str, Dict[str, float]]:
        return {
            "mean": dict(self.scaler_mean),
            "scale": dict(self.scaler_scale),
        }

    def to_dict(self) -> Dict[str, object]:
        return {
            "config": self.config,
            "n_fit": self.n_fit,
            "feature_columns": list(FEATURE_COLUMNS),
            "background_columns": self.background_columns,
            "month": {
                "levels": list(self.month_levels),
                "baseline": self.month_baseline,
            },
            "weekend": {"baseline": False, "column": "Weekend_True"},
            "traffic": {
                "retained_levels": list(self.traffic_retained),
                "baseline": self.traffic_baseline,
                "rare_levels": list(self.traffic_rare_levels),
                "has_rare": self.traffic_has_rare,
                "rare_column": RARE_COLUMN if self.traffic_rare_estimable else None,
                "rare_estimable": self.traffic_rare_estimable,
                "unseen_handling": self.traffic_unseen_handling(),
                "min_share": self.traffic_min_share,
            },
            "visitor": {
                "levels": list(self.visitor_levels),
                "baseline": self.visitor_baseline,
            },
            "zero_duration": {
                "column": ZERO_DURATION_COLUMN,
                "rule": self.zero_duration_rule,
            },
            "scaler": {
                "ddof": 0,
                "mean": dict(self.scaler_mean),
                "scale": dict(self.scaler_scale),
            },
            "derived": {
                "ddof": 0,
                "mean": dict(self.derived_mean),
                "scale": dict(self.derived_scale),
            },
            "pca": {
                "n_components": self.pca_n_components,
                "explained_variance_ratio": list(
                    self.pca_explained_variance_ratio
                ),
                "fitted_on": "六项 z（log1p 后按拟合集标准化）",
            },
            "unseen_policy": dict(self.unseen_policy),
            "design_columns": {
                design: design_columns(self, design)
                for design in DESIGNS
                if design != "pca"
            },
            "pca_columns_by_k": {
                k: design_columns(self, "pca", pca_k=k) for k in range(1, 7)
            },
        }


def design_columns(
    fitted: FittedFeatures,
    design: str,
    pca_k: Optional[int] = None,
    include_intercept: bool = False,
) -> List[str]:
    """返回某一 DESIGN 的固定列顺序（不含数据）。"""
    if design not in DESIGNS:
        raise ValueError(f"未知 design：{design}；可选 {DESIGNS}")

    bg = fitted.background_columns
    if design == "background":
        cols = list(bg)
    elif design == "base":
        cols = list(bg) + [ZERO_DURATION_COLUMN] + list(Z_COLUMNS)
    elif design == "quad":
        cols = (
            list(bg)
            + [ZERO_DURATION_COLUMN]
            + list(Z_COLUMNS)
            + [T_SQ_COLUMN]
        )
    elif design == "extended":
        cols = (
            list(bg)
            + [ZERO_DURATION_COLUMN]
            + list(Z_COLUMNS)
            + [T_SQ_COLUMN, T_NEW_COLUMN]
        )
        if "Other" in fitted.visitor_levels:
            cols.append(T_OTHER_COLUMN)
    elif design == "pca":
        if pca_k is None:
            pca_k = fitted.pca_n_components
        if not 1 <= int(pca_k) <= fitted.pca_n_components:
            raise ValueError(
                f"pca_k 必须在 1～{fitted.pca_n_components} 之间，收到 {pca_k}"
            )
        cols = list(bg) + [ZERO_DURATION_COLUMN] + [
            f"PC{i}" for i in range(1, int(pca_k) + 1)
        ]
    else:  # raw
        cols = (
            list(bg)
            + [ZERO_DURATION_COLUMN]
            + list(FEATURE_COLUMNS)
        )

    if include_intercept:
        cols = [INTERCEPT_COLUMN] + cols
    return cols


def columns_sha256(X: pd.DataFrame) -> str:
    """D 的统一算法：按列顺序拼接列名后求 SHA-256。

    只对列名求哈希，不加数值、不加截距列。C 的 ridge/lasso 与 B 的
    extended 必须用同一份设计矩阵列顺序，否则哈希不同。
    """
    h = hashlib.sha256("\n".join(map(str, X.columns)).encode("utf-8"))
    return h.hexdigest()


def design_sha256(X: pd.DataFrame) -> str:
    """D 的统一算法：列名 + float64 数值矩阵（C 顺序）求 SHA-256。

    不加截距列；X 的行顺序必须与拟合时的 train 或 train+val 完全一致。
    """
    h = hashlib.sha256("\n".join(map(str, X.columns)).encode("utf-8"))
    h.update(X.to_numpy(dtype="float64").tobytes())
    return h.hexdigest()


def fit_features(
    train_df: pd.DataFrame,
    pca_k: Optional[int] = None,
    config: str = "main",
    traffic_min_share: float = DEFAULT_TRAFFIC_MIN_SHARE,
    pca_n_components: int = DEFAULT_PCA_COMPONENTS,
) -> FittedFeatures:
    """在拟合集上学习全部可拟合变换，返回 ``FittedFeatures``。

    只接收 train（开发阶段）或 train+val（最终重拟合）。不得把
    val/test 传入这里学习均值、尺度、类别水平或 PCA。

    ``pca_k`` 是为兼容原接口保留的关键字：它表示拟合几个 PC（1～6），
    会覆盖 ``pca_n_components``。C 做 PCA 时通常只关心这个参数。
    """
    if pca_k is not None:
        pca_n_components = int(pca_k)
    if config not in ("main", "keep_dup", "keep_other"):
        raise ValueError(f"未知 config：{config}")
    _require_columns(
        train_df,
        list(FEATURE_COLUMNS) + BACKGROUND_COLUMNS,
        "fit_features(train_df)",
    )
    if len(train_df) < 2:
        raise ValueError("拟合集样本太少")

    work = train_df.copy()
    work["Month"] = _clean_text(work["Month"])
    work["VisitorType"] = _clean_text(work["VisitorType"])
    work["TrafficType"] = pd.to_numeric(
        work["TrafficType"], errors="raise"
    ).astype(int)
    work["Weekend"] = _as_bool(work["Weekend"])

    feature_values = work[FEATURE_COLUMNS].astype(float)
    if feature_values.isna().any().any():
        raise ValueError("六项浏览指标存在缺失值")
    if (feature_values < 0).any().any():
        raise ValueError("六项浏览指标存在负值，不能直接 log1p")

    log_values = np.log1p(feature_values)
    scaler_mean = {
        col: float(log_values[col].mean()) for col in FEATURE_COLUMNS
    }
    scaler_scale = {
        col: _std_ddof0(log_values[col].to_numpy()) for col in FEATURE_COLUMNS
    }
    z = pd.DataFrame(
        {
            col: (
                log_values[col].to_numpy() - scaler_mean[col]
            )
            / scaler_scale[col]
            for col in FEATURE_COLUMNS
        },
        index=work.index,
    )

    # 派生列：平方与交互，按拟合集再标准化（手册 3.1）。
    t = z[DURATION_COLUMN]
    new_indicator = (work["VisitorType"] == "New_Visitor").astype(float)
    other_indicator = (work["VisitorType"] == "Other").astype(float)
    derived_raw = {
        T_SQ_COLUMN: t.to_numpy() ** 2,
        T_NEW_COLUMN: (t * new_indicator).to_numpy(),
        T_OTHER_COLUMN: (t * other_indicator).to_numpy(),
    }
    derived_mean = {
        key: float(np.mean(values)) for key, values in derived_raw.items()
    }
    derived_scale = {
        key: _std_ddof0(values) for key, values in derived_raw.items()
    }

    # TrafficType：只看频数，<1% 合并；不按购买率合并。
    traffic_counts = work["TrafficType"].value_counts()
    shares = traffic_counts / len(work)
    rare_levels = sorted(
        int(level)
        for level, share in shares.items()
        if float(share) < float(traffic_min_share)
    )
    retained_levels = sorted(
        int(level)
        for level, share in shares.items()
        if float(share) >= float(traffic_min_share)
    )
    if not retained_levels:
        raise ValueError("TrafficType 没有占比 >= 1% 的保留水平")
    if 2 in retained_levels:
        traffic_baseline = 2
    else:
        traffic_baseline = max(
            retained_levels,
            key=lambda level: (int(traffic_counts.loc[level]), -int(level)),
        )

    month_levels = sorted(work["Month"].unique().tolist())
    if "May" in month_levels:
        month_baseline = "May"
    else:
        month_baseline = _mode_level(work["Month"])

    visitor_levels = sorted(work["VisitorType"].unique().tolist())
    if "Returning_Visitor" in visitor_levels:
        visitor_baseline = "Returning_Visitor"
    else:
        visitor_baseline = _mode_level(work["VisitorType"])

    n_components = int(min(pca_n_components, len(work), len(FEATURE_COLUMNS)))
    if n_components < 1:
        raise ValueError("PCA 至少需要 1 个成分")
    pca = PCA(n_components=n_components, svd_solver="full")
    pca.fit(z.to_numpy(dtype=float))

    return FittedFeatures(
        config=config,
        n_fit=int(len(work)),
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
        derived_mean=derived_mean,
        derived_scale=derived_scale,
        month_levels=month_levels,
        month_baseline=month_baseline,
        visitor_levels=visitor_levels,
        visitor_baseline=visitor_baseline,
        traffic_retained=retained_levels,
        traffic_baseline=int(traffic_baseline),
        traffic_rare_levels=rare_levels,
        traffic_has_rare=bool(rare_levels),
        pca=pca,
        pca_n_components=n_components,
        pca_explained_variance_ratio=[
            float(x) for x in pca.explained_variance_ratio_
        ],
        traffic_min_share=float(traffic_min_share),
    )


def _build_background(
    df: pd.DataFrame, fitted: FittedFeatures
) -> Dict[str, pd.Series]:
    """构造背景哑变量，列顺序与 ``fitted.background_columns`` 一致。"""
    cols: Dict[str, pd.Series] = {}
    month = _clean_text(df["Month"])
    for level in fitted.month_levels:
        if level != fitted.month_baseline:
            cols[f"Month_{level}"] = (month == level).astype(float)

    cols["Weekend_True"] = _as_bool(df["Weekend"]).astype(float)

    # 手册 2.3：拟合集稀有水平与未见水平一律映射为 __rare__。拟合集没有稀有
    # 水平时 __rare__ 在拟合集是空列，按“空列只在拟合集检测”不建 rare 列，
    # 于是 __rare__ 的各哑变量全为 0，与基线编码相同（见 traffic_unseen_handling）。
    traffic = pd.to_numeric(df["TrafficType"], errors="raise").astype(int)
    retained_labels = {str(int(x)) for x in fitted.traffic_retained}
    traffic_label = traffic.astype(str).where(
        traffic.astype(str).isin(retained_labels), RARE_LABEL
    )
    for level in fitted.traffic_retained:
        if level != fitted.traffic_baseline:
            cols[f"TrafficType_{level}"] = (
                traffic_label == str(level)
            ).astype(float)
    if fitted.traffic_rare_estimable:
        cols[RARE_COLUMN] = (traffic_label == RARE_LABEL).astype(float)

    visitor = _clean_text(df["VisitorType"])
    for level in fitted.visitor_levels:
        if level != fitted.visitor_baseline:
            cols[f"VisitorType_{level}"] = (visitor == level).astype(float)

    # 按固定顺序返回，防止字典插入顺序在不同分支下变化。
    return {col: cols[col] for col in fitted.background_columns}


def transform(
    df: pd.DataFrame,
    fitted: FittedFeatures,
    design: str = "base",
    pca_k: Optional[int] = None,
    include_intercept: bool = False,
) -> pd.DataFrame:
    """用 ``fitted`` 生成设计矩阵，不重新学习任何参数。

    返回 DataFrame，列顺序固定，索引与 ``df`` 对齐。
    """
    if design not in DESIGNS:
        raise ValueError(f"未知 design：{design}；可选 {DESIGNS}")
    _require_columns(
        df,
        list(FEATURE_COLUMNS) + BACKGROUND_COLUMNS,
        "transform(df)",
    )
    work = df.copy()
    work["Month"] = _clean_text(work["Month"])
    work["VisitorType"] = _clean_text(work["VisitorType"])
    work["TrafficType"] = pd.to_numeric(
        work["TrafficType"], errors="raise"
    ).astype(int)
    work["Weekend"] = _as_bool(work["Weekend"])

    feature_values = work[FEATURE_COLUMNS].astype(float)
    if feature_values.isna().any().any():
        raise ValueError("六项浏览指标存在缺失值")
    if (feature_values < 0).any().any():
        raise ValueError("六项浏览指标存在负值，不能直接 log1p")
    log_values = np.log1p(feature_values)
    z = pd.DataFrame(
        {
            col: (
                log_values[col].to_numpy() - fitted.scaler_mean[col]
            )
            / fitted.scaler_scale[col]
            for col in FEATURE_COLUMNS
        },
        index=work.index,
    )

    zero_duration = (
        (feature_values[PRODUCT_COUNT_COLUMN] > 0)
        & (feature_values[DURATION_COLUMN] == 0)
    ).astype(float)

    bg = _build_background(work, fitted)

    if design == "background":
        parts = dict(bg)
    elif design in ("base", "quad", "extended"):
        parts = dict(bg)
        parts[ZERO_DURATION_COLUMN] = zero_duration
        for col in FEATURE_COLUMNS:
            parts[f"z_{col}"] = z[col]
        if design in ("quad", "extended"):
            t = z[DURATION_COLUMN]
            parts[T_SQ_COLUMN] = (
                t.to_numpy() ** 2 - fitted.derived_mean[T_SQ_COLUMN]
            ) / fitted.derived_scale[T_SQ_COLUMN]
        if design == "extended":
            t = z[DURATION_COLUMN]
            new_indicator = (
                work["VisitorType"] == "New_Visitor"
            ).astype(float)
            parts[T_NEW_COLUMN] = (
                (t * new_indicator).to_numpy()
                - fitted.derived_mean[T_NEW_COLUMN]
            ) / fitted.derived_scale[T_NEW_COLUMN]
            if "Other" in fitted.visitor_levels:
                other_indicator = (
                    work["VisitorType"] == "Other"
                ).astype(float)
                parts[T_OTHER_COLUMN] = (
                    (t * other_indicator).to_numpy()
                    - fitted.derived_mean[T_OTHER_COLUMN]
                ) / fitted.derived_scale[T_OTHER_COLUMN]
    elif design == "pca":
        if pca_k is None:
            raise ValueError("design='pca' 时必须给出 pca_k")
        if not 1 <= int(pca_k) <= fitted.pca_n_components:
            raise ValueError(
                f"pca_k 必须在 1～{fitted.pca_n_components} 之间，收到 {pca_k}"
            )
        scores = fitted.pca.transform(z.to_numpy(dtype=float))
        parts = dict(bg)
        parts[ZERO_DURATION_COLUMN] = zero_duration
        for i in range(int(pca_k)):
            parts[f"PC{i + 1}"] = scores[:, i]
    else:  # raw
        parts = dict(bg)
        parts[ZERO_DURATION_COLUMN] = zero_duration
        for col in FEATURE_COLUMNS:
            parts[col] = feature_values[col]

    if include_intercept:
        parts[INTERCEPT_COLUMN] = pd.Series(1.0, index=work.index)
    columns = design_columns(
        fitted, design, pca_k=pca_k, include_intercept=include_intercept
    )
    matrix = pd.DataFrame(
        {col: parts[col] for col in columns}, index=work.index
    ).astype(float)
    return matrix


def unseen_report(
    df: pd.DataFrame, fitted: FittedFeatures
) -> pd.DataFrame:
    """统计 transform 时遇到的未见类别，便于登记与交接。

    只读取 ``fitted`` 中已学到的水平，不改变任何映射规则。
    """
    _require_columns(
        df, ["Month", "VisitorType", "TrafficType"], "unseen_report(df)"
    )
    rows = []

    month = _clean_text(df["Month"])
    unseen_month = sorted(set(month.unique()) - set(fitted.month_levels))
    rows.append(
        {
            "variable": "Month",
            "n_rows_unseen": int(month.isin(unseen_month).sum()),
            "unseen_values": ", ".join(unseen_month) if unseen_month else "",
            "policy": fitted.unseen_policy["Month"],
        }
    )

    visitor = _clean_text(df["VisitorType"])
    unseen_visitor = sorted(
        set(visitor.unique()) - set(fitted.visitor_levels)
    )
    rows.append(
        {
            "variable": "VisitorType",
            "n_rows_unseen": int(visitor.isin(unseen_visitor).sum()),
            "unseen_values": (
                ", ".join(unseen_visitor) if unseen_visitor else ""
            ),
            "policy": fitted.unseen_policy["VisitorType"],
        }
    )

    traffic = pd.to_numeric(df["TrafficType"], errors="raise").astype(int)
    known = set(int(x) for x in fitted.traffic_retained) | set(
        int(x) for x in fitted.traffic_rare_levels
    )
    unseen_traffic = sorted(set(int(x) for x in traffic.unique()) - known)
    rows.append(
        {
            "variable": "TrafficType",
            "n_rows_unseen": int(traffic.isin(unseen_traffic).sum()),
            "unseen_values": (
                ", ".join(str(x) for x in unseen_traffic)
                if unseen_traffic
                else ""
            ),
            "policy": fitted.unseen_policy["TrafficType"],
            "handling": fitted.traffic_unseen_handling(),
        }
    )
    rows[0]["handling"] = "映射为基线（所有 Month 哑变量取 0）"
    rows[1]["handling"] = "映射为基线（所有 VisitorType 哑变量取 0）"
    return pd.DataFrame(rows)
