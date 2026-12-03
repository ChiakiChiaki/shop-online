# -*- coding: utf-8 -*-
"""数据体检脚本：只读，不改动任何文件。

用途：清洗前先看清数据长什么样，并核对手册里引用的数据事实是否属实。

用法（为避免导入本目录下的同名文件，统一加 -I 运行）：
    python -I src/inspect_data.py
    python -I src/inspect_data.py 路径/到/其他.csv

默认读取 data/raw/online_shoppers_intention.csv。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Windows 控制台默认 GBK，输出被重定向时会乱码；统一按 UTF-8 输出
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DEFAULT_PATH = Path("data/raw/online_shoppers_intention.csv")

NUM_COLS = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
]
BROWSE_COLS = NUM_COLS[:6]
CAT_COLS = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend"]

MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def section(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def load(path):
    df = pd.read_csv(path)
    for col in ("Weekend", "Revenue"):
        df[col] = df[col].astype(str).str.upper().map({"TRUE": True, "FALSE": False})
    return df


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH
    if not path.exists():
        sys.exit(f"找不到文件：{path}")

    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 80)

    df = load(path)
    n = len(df)

    # ---------------------------------------------------------------- 1
    section("1. 规模与类型")
    print(f"文件：{path}")
    print(f"行 × 列：{df.shape[0]} × {df.shape[1]}")
    print(f"列名：{list(df.columns)}")
    print()
    info = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "缺失": df.isna().sum(),
        "取值数": df.nunique(),
        "示例": [df[c].dropna().iloc[0] for c in df.columns],
    })
    print(info.to_string())

    # ---------------------------------------------------------------- 2
    section("2. 缺失与重复")
    print(f"缺失值合计：{int(df.isna().sum().sum())}")
    dup = df.duplicated(keep=False)
    print(f"完全重复行（含首次出现）：{int(dup.sum())}，需删除的冗余行：{int(df.duplicated().sum())}")
    if dup.any():
        print(f"重复行中未购买（Revenue=False）的比例：{df.loc[dup, 'Revenue'].eq(False).mean():.2%}")
        print(f"删重复后行数：{n - int(df.duplicated().sum())}")

    # ---------------------------------------------------------------- 3
    section("3. 目标变量 Revenue")
    vc = df["Revenue"].value_counts().sort_index()
    print(pd.DataFrame({
        "条数": vc,
        "占比%": (vc / n * 100).round(2),
    }).to_string())
    print(f"\n正例比例：{df['Revenue'].mean():.4%}")
    print(f"全猜“不购买”的准确率：{1 - df['Revenue'].mean():.2%}  ← 所以不能用准确率")

    # ---------------------------------------------------------------- 4
    section("4. 数值字段")
    desc = df[NUM_COLS].describe(percentiles=[0.5, 0.9, 0.99]).T
    desc["零值占比%"] = (df[NUM_COLS].eq(0).mean() * 100).round(2)
    desc["偏度"] = df[NUM_COLS].skew().round(2)
    show = desc[["mean", "50%", "90%", "99%", "max", "零值占比%", "偏度"]].round(2)
    show.columns = ["均值", "中位数", "P90", "P99", "最大", "零值占比%", "偏度"]
    print(show.to_string())

    print("\n-- 浏览指标与 Revenue 的关系（购买 vs 未购买的中位数）")
    grp = df.groupby("Revenue")[BROWSE_COLS].median().T
    grp.columns = ["未购买", "购买"]
    print(grp.round(2).to_string())

    # ---------------------------------------------------------------- 5
    section("5. 分类字段")
    for col in CAT_COLS:
        print(f"\n-- {col}（{df[col].nunique()} 个取值）")
        g = df.groupby(col, observed=True)["Revenue"].agg(条数="size", 购买率="mean")
        g["占比%"] = (g["条数"] / n * 100).round(2)
        g["购买率%"] = (g["购买率"] * 100).round(2)
        g = g.drop(columns="购买率")
        if col == "Month":
            g = g.reindex([m for m in MONTH_ORDER if m in g.index])
            print(g.to_string())
        else:
            g = g.sort_values("条数", ascending=False)
            if len(g) > 12:
                head = g.head(10)
                tail = g.iloc[10:]
                print(head.to_string())
                print(f"    其余 {len(tail)} 类合计：{int(tail['条数'].sum())} 条 "
                      f"（{tail['占比%'].sum():.2f}%），购买率 {tail['购买率%'].mul(tail['条数']).sum() / tail['条数'].sum():.2f}%")
            else:
                print(g.to_string())

    # ---------------------------------------------------------------- 6
    section("6. 相关结构")
    corr_df = df[NUM_COLS + ["Revenue"]].astype(float)
    print("-- Pearson（含 Revenue）")
    print(corr_df.corr().round(3).to_string())
    print("\n-- 六项浏览指标的 Spearman（对数变换后更该看这个）")
    print(df[BROWSE_COLS].corr(method="spearman").round(3).to_string())

    # ---------------------------------------------------------------- 7
    section("7. 与手册第 2、5 节的数据事实核对")
    checks = []

    def add(name, actual, expect):
        checks.append({"核对项": name, "实测": actual, "手册": expect})

    add("总行数", n, 12330)
    add("总列数", df.shape[1], 18)
    add("缺失值", int(df.isna().sum().sum()), 0)
    add("完全重复行", int(df.duplicated().sum()), 125)
    add("正例比例", f"{df['Revenue'].mean():.2%}", "15.47%")
    add("Other 访客", int((df["VisitorType"] == "Other").sum()), 85)
    add("商品页>0 但时长为 0", int(((df["ProductRelated"] > 0) & (df["ProductRelated_Duration"] == 0)).sum()), 717)
    add("Feb 条数", int((df["Month"] == "Feb").sum()), 184)
    add("June 条数", int((df["Month"] == "June").sum()), 288)
    add("缺失月份", ", ".join(m for m in ["Jan", "Apr"] if m not in set(df["Month"])), "Jan, Apr")
    add("New_Visitor 购买率", f"{df.loc[df['VisitorType'] == 'New_Visitor', 'Revenue'].mean():.2%}", "24.91%")
    add("信息类计数零值占比", f"{df['Informational'].eq(0).mean():.2%}", "78.66%")
    add("信息类时长零值占比", f"{df['Informational_Duration'].eq(0).mean():.2%}", "80.49%")
    add("PageValues=0 占比（未购买）",
        f"{df.loc[~df['Revenue'], 'PageValues'].eq(0).mean():.2%}", "88.56%")
    add("PageValues=0 占比（购买）",
        f"{df.loc[df['Revenue'], 'PageValues'].eq(0).mean():.2%}", "19.39%")
    print(pd.DataFrame(checks).to_string())

    # ---------------------------------------------------------------- 8
    section("8. 清洗前需要注意的几处")
    zero_dur = ((df["ProductRelated"] > 0) & (df["ProductRelated_Duration"] == 0))
    print(f"1) 商品页计数 > 0 但时长为 0：{int(zero_dur.sum())} 条 "
          f"({zero_dur.mean():.2%})，其中购买 {int(df.loc[zero_dur, 'Revenue'].sum())} 条")
    print("   处理归 features.py（零时长哑变量），不进 clean.py。")
    small = df["Month"].value_counts()
    print(f"2) 月份最小格子：{small.idxmin()} {int(small.min())} 条，"
          f"正例 {int(df.loc[df['Month'] == small.idxmin(), 'Revenue'].sum())} 条")
    tt = df["TrafficType"].value_counts(normalize=True)
    print(f"3) TrafficType 共 {len(tt)} 类，占比 <1% 的 {int((tt < 0.01).sum())} 类，"
          f"合计 {tt[tt < 0.01].sum():.2%}")
    print(f"4) 无用户 ID、无日期，只有月份 → 划分的是“访问”不是“人”，措辞不能写成“新用户”")
    print("5) PageValues：涉及交易价值构造，无法核验生成时点及是否含当前访问信息，保守排除"
          "（相关性强不等于已证实泄漏）")
    print("   BounceRates / ExitRates：页面分析指标，为聚焦六项浏览指标而排除，不称标签泄漏")


if __name__ == "__main__":
    main()
