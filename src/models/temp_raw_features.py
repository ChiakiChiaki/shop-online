# -*- coding: utf-8 -*-
"""【临时】raw 设计矩阵的桥接实现（D 写，仅供 B 交付前跑通树模型）。

正式口径以 B 的 ``src/features.py`` 为准。B 的 ``fit_features`` / ``transform``
实现后，``trees.py`` 会自动改用 B 的版本；本文件随后可删除。用本文件得到的
任何结果都不能写进论文，refit 阶段默认拒绝使用它。

按手册 2.3、3.1 的 raw 设计：背景编码 + q + 六项原始指标。

- 六项浏览指标保持原值（树对单调变换不敏感，不做 log1p / 标准化）；
- q = 1(ProductRelated > 0 且 ProductRelated_Duration == 0)；
- Month、VisitorType、TrafficType 独热编码，水平只在拟合集学习；
- TrafficType 拟合集频数占比 < TRAFFIC_MIN_SHARE 的水平及未见水平并入 __rare__；
- Month、VisitorType 的未见水平全部列为 0；Weekend 转 0/1。
"""

from __future__ import annotations

import pandas as pd

try:
    from .. import config
except ImportError:
    import config

FEATURE_COLUMNS = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
]
RARE = "__rare__"


BASE_MONTH = "May"
BASE_VISITOR = "Returning_Visitor"
BASE_TRAFFIC = 2


def fit_raw(train_df: pd.DataFrame) -> dict:
    """学习类别水平；按手册 2.3 的固定基线不生成基线列。"""
    share = train_df["TrafficType"].value_counts(normalize=True)
    keep = sorted(share[share >= config.TRAFFIC_MIN_SHARE].index.tolist())
    rare = sorted(share[share < config.TRAFFIC_MIN_SHARE].index.tolist())
    # TrafficType 基线为 2；拟合集不保留 2 时取频数最多的保留水平并记录
    if BASE_TRAFFIC in keep:
        base_traffic = BASE_TRAFFIC
    else:
        base_traffic = share[share.index.isin(keep)].idxmax()
    return {
        "source": "temporary",
        "traffic_keep": keep,
        "traffic_rare": rare,
        "traffic_base": base_traffic,
        "month_levels": sorted(train_df["Month"].unique().tolist()),
        "visitor_levels": sorted(train_df["VisitorType"].unique().tolist()),
    }


def transform_raw(df: pd.DataFrame, fitted: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in FEATURE_COLUMNS:
        out[c] = df[c].astype(float)
    out["zero_product_duration"] = (
        (df["ProductRelated"] > 0) & (df["ProductRelated_Duration"] == 0)).astype(float)
    out["Weekend"] = df["Weekend"].astype(bool).astype(float)
    for m in fitted["month_levels"]:
        if m != BASE_MONTH:
            out[f"Month={m}"] = (df["Month"] == m).astype(float)
    for v in fitted["visitor_levels"]:
        if v != BASE_VISITOR:
            out[f"VisitorType={v}"] = (df["VisitorType"] == v).astype(float)
    tt = df["TrafficType"].where(df["TrafficType"].isin(fitted["traffic_keep"]), RARE)
    for t in fitted["traffic_keep"] + [RARE]:
        if t != fitted["traffic_base"]:
            out[f"TrafficType={t}"] = (tt == t).astype(float)
    return out
