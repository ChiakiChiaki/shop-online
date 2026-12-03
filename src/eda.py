# -*- coding: utf-8 -*-
"""探索性分析：只读 data/dev/main 的 train/val、split_index.csv 与原始文件，输出到 output_eda/。

test 只由 D 读取，不参与 EDA。
第一步是表结构审计（行列、类型、缺失、口径与派生关系），之后才是分布与关系图。
不训练任何模型，不改任何数据。
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

OUT = config.PROJECT_ROOT / "output_eda"

BROWSE = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
]
MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

NUM_COLS = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
]
CAT_COLS = ["Month", "OperatingSystems", "Browser", "Region",
            "TrafficType", "VisitorType", "Weekend"]
TARGET = "Revenue"

C_BUY = "#2F6D8F"
C_NO = "#B8C9D4"
C_MID = "#8FA9B8"

# 雅黑排第一：Windows 上出图与原版一致；后面几项让 macOS/Linux 复现时中文不变方框
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "PingFang SC", "Hiragino Sans GB", "Heiti TC",
    "Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def save(fig, name):
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  {path.name}")


def _type_label(s):
    if pd.api.types.is_bool_dtype(s):
        return "布尔"
    if pd.api.types.is_integer_dtype(s):
        return "整数"
    if pd.api.types.is_float_dtype(s):
        return "浮点"
    return "字符串"


def table_structure(df, split, raw_path):
    """第一步：表结构。

    对应第四课时的四个方面之一：行列、类型、缺失、口径与派生关系。
    这里只描述数据，不做任何推断，也不作图。
    """
    lines = []
    add = lines.append
    raw = pd.read_csv(raw_path)

    add("探索性分析 · 第一步：表结构")
    add("（第四课时：表结构 → 时间与顺序 → 单变量分布 → 变量间关系）")
    add("")

    add("一、规模与来源")
    add(f"原始文件 {raw.shape[0]:,} 行 × {raw.shape[1]} 列 → EDA 样本（main 的 train+val）"
        f"{len(df):,} 行 × {df.shape[1]} 列（id + group_id + {df.shape[1] - 2} 个字段）；test 未参与")
    add(f"id：唯一 = {df['id'].is_unique}，范围 {df['id'].min():,}–{df['id'].max():,}"
        "（保留原始文件行号，可回溯到清洗前的记录）")

    merged = split.merge(df[["id", TARGET]], on="id", how="left", validate="one_to_one")
    clean_ids, split_ids = set(df["id"]), set(split["id"])
    add(f"split_index：{len(split):,} 行；覆盖 EDA 样本全部 id = {clean_ids <= split_ids}；"
        f"比 EDA 样本多 {len(split_ids - clean_ids):,} 个 id（test 与被清洗删除的行）；"
        f"id 重复 {int(split['id'].duplicated().sum())} 条")
    ct = pd.crosstab(merged["split"], merged[TARGET]).reindex(["train", "val"])
    ct.columns = ["未购买", "购买"]
    ct["合计"] = ct.sum(axis=1)
    ct["购买率%"] = (ct["购买"] / ct["合计"] * 100).round(2)
    add(ct.to_string())
    add("（test 不参与 EDA，未列入）")
    add("")

    add("二、字段类型与取值范围")
    add(f"-- 数值字段（{len(NUM_COLS)} 个）")
    desc = df[NUM_COLS].describe(percentiles=[0.01, 0.5, 0.99]).T
    num_tab = pd.DataFrame({
        "类型": [_type_label(df[c]) for c in NUM_COLS],
        "最小": desc["min"],
        "P1": desc["1%"],
        "中位数": desc["50%"],
        "P99": desc["99%"],
        "最大": desc["max"],
        "零值%": (df[NUM_COLS].eq(0).mean() * 100),
    }).round(2)
    add(num_tab.to_string())
    add("")

    add(f"-- 分类字段（{len(CAT_COLS)} 个；Month 按日历顺序，其余按条数降序）")
    cat_rows = []
    for col in CAT_COLS:
        vc = df[col].value_counts()
        if col == "Month":
            vc = vc.reindex([m for m in MONTHS if m in vc.index])
        limit = len(vc) if col == "Month" else 8
        shown = " / ".join(f"{k} {v:,}" for k, v in vc.head(limit).items())
        if len(vc) > limit:
            shown += f" / 其余 {len(vc) - limit} 类"
        cat_rows.append({"字段": col, "类型": _type_label(df[col]),
                         "取值数": len(vc), "取值（条数）": shown})
    add(pd.DataFrame(cat_rows).to_string(index=False))
    add("")

    add("三、缺失与重复")
    miss = df.isna().sum()
    if int(miss.sum()) == 0:
        add(f"缺失值合计 0（{df.shape[1]} 列均无缺失）")
    else:
        add(f"缺失值合计 {int(miss.sum())}：" +
            "，".join(f"{c} {int(n)}" for c, n in miss[miss > 0].items()))
    add(f"完全重复行（{df.shape[1]} 列全相同）：{int(df.duplicated().sum())}；"
        f"id 重复：{int(df['id'].duplicated().sum())}")
    add("")

    add("四、目标变量")
    vc = df[TARGET].value_counts()
    add(f"Revenue：False {vc[False]:,}（{vc[False] / len(df):.2%}）/ "
        f"True {vc[True]:,}（{vc[True] / len(df):.2%}）")
    add(f"全猜“不购买”的准确率 = {1 - df[TARGET].mean():.2%}，所以不能用准确率评价模型")
    add("")

    add("五、口径与派生关系（描述统计看不出来的部分）")
    add("- 一行 = 一次会话；原始数据构造时保证每条会话来自不同用户。"
        "列中没有用户 ID、没有日期，Month 只到月份，因此全文称“记录 / 会话”，不得写成“新用户 / 老用户”。")

    zero_dur = (df["ProductRelated"] > 0) & (df["ProductRelated_Duration"] == 0)
    add(f"- 计数与时长是同一页面类别的成对字段。商品页计数 > 0 但时长为 0："
        f"{int(zero_dur.sum())} 条（其中购买 {int(df.loc[zero_dur, TARGET].sum())} 条），"
        "归 features.py 的零时长哑变量，不在清洗层处理。")

    dur_cols = [c for c in NUM_COLS if c.endswith("_Duration")]
    nonint = (df[dur_cols].mod(1) != 0).any(axis=1)
    add(f"- 三项 Duration 官方称“总时长”，但有 {int(nonint.sum()):,} 行不是整数；"
        "这是数据事实，官方文档没有解释成因。")

    pv0 = df.groupby(TARGET)["PageValues"].apply(lambda s: (s == 0).mean() * 100)
    add(f"- PageValues 为 0 的比例：未购买 {pv0[False]:.2f}%，购买 {pv0[True]:.2f}%。"
        "PageValues 涉及交易价值构造，现有文件无法核验其生成时点及是否包含当前访问的信息，保守排除"
        "（相关性强本身不能证明逐行标签泄漏）；BounceRates、ExitRates 是页面分析指标，"
        "为聚焦六项浏览指标而排除，不称为标签泄漏。三者均不进主模型，不追加对照模型。")

    n_feb = int((df["Month"] == "Feb").sum())
    add(f"- Month 缺 Jan、Apr；Feb {n_feb} 条，其中购买 "
        f"{int(df.loc[df['Month'] == 'Feb', TARGET].sum())} 条（系数不稳定，论文需标注）。")

    add(f"- VisitorType 仅 {df['VisitorType'].nunique()} 类（Other 已删）；"
        f"TrafficType 样本内 {df['TrafficType'].nunique()} 类"
        f"（原始 {raw['TrafficType'].nunique()} 类）；"
        "频数 <1% 的类别由 features.py 在训练内合并，不在 clean.py 处理。")

    add(f"- 匿名编号：OperatingSystems {df['OperatingSystems'].nunique()} 类、"
        f"Browser {df['Browser'].nunique()} 类、Region {df['Region'].nunique()} 类；"
        "官方未公布对应关系，不得编造映射。")

    add(f"- SpecialDay 只有 {df['SpecialDay'].nunique()} 个水平，"
        f"{df['SpecialDay'].eq(0).mean():.2%} 为 0，主模型不用。")

    add("- 全部字段无缺失；数据的主要问题是零值堆积与长尾，不是缺失。")
    add("")

    add("六、由表结构决定的下一步")
    add("- 单变量：看偏度、零值堆积与 P99 之外的极值（fig2–fig4）。")
    add("- 变量间：计数与时长高度相关（ProductRelated 与 ProductRelated_Duration 的 Pearson 0.86），"
        "关系图与共线性处理都要按这个事实来（fig5）。")
    add(f"- 目标不平衡（{df[TARGET].mean():.2%}）：评价用 log loss / AUC / AP，不用准确率。")

    return lines


def write_table_structure(df, split, raw_path):
    lines = table_structure(df, split, raw_path)
    path = OUT / "表结构.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  {path.name}")


def fig_target(df):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    vc = df["Revenue"].value_counts().sort_index()
    bars = ax.bar(["未购买", "购买"], vc.values, color=[C_NO, C_BUY], width=0.55)
    for b, v in zip(bars, vc.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n{v / len(df):.2%}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("会话数")
    ax.set_ylim(0, vc.max() * 1.22)
    ax.set_title("目标变量分布", fontsize=11)
    save(fig, "fig1_目标变量.png")


def fig_dist(df, log=False):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6))
    for ax, col in zip(axes.ravel(), BROWSE):
        s = np.log1p(df[col]) if log else df[col]
        ax.hist(s, bins=50, color=C_MID, edgecolor="white", linewidth=0.3)
        ax.set_title(col, fontsize=9)
        ax.tick_params(labelsize=8)
        if log:
            ax.set_xlabel("log(1+x)", fontsize=8)
    fig.suptitle("六项浏览指标分布" + ("（log1p 变换后）" if log else "（原始值）"), fontsize=12)
    fig.tight_layout()
    save(fig, "fig3_浏览指标_log.png" if log else "fig2_浏览指标_原始.png")


def fig_zero(df):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    z = df[BROWSE].eq(0).mean().mul(100).sort_values()
    bars = ax.barh(z.index, z.values, color=C_MID)
    for b, v in zip(bars, z.values):
        ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("零值占比（%）")
    ax.set_title("六项浏览指标的零值占比", fontsize=11)
    ax.tick_params(labelsize=8)
    save(fig, "fig4_零值占比.png")


def fig_corr(df):
    cols = BROWSE + ["Revenue"]
    corr = df[cols].astype(float).corr()
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(cols, fontsize=8)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Pearson 相关系数", fontsize=11)
    save(fig, "fig5_相关矩阵.png")


def fig_category(df):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    m = df.groupby("Month", observed=True)["Revenue"].agg(["size", "mean"]).reindex(MONTHS)
    ax = axes[0]
    bars = ax.bar(m.index, m["mean"] * 100, color=C_BUY, width=0.62)
    for b, val, n in zip(bars, m["mean"] * 100, m["size"]):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.6, f"n={int(n)}",
                ha="center", va="bottom", fontsize=6, rotation=90)
    ax.axhline(df["Revenue"].mean() * 100, color="#C0504D", ls="--", lw=1)
    ax.text(-0.4, df["Revenue"].mean() * 100, f"全体 {df['Revenue'].mean():.1%}",
            color="#C0504D", fontsize=7, va="bottom", ha="left")
    ax.set_title("按月购买率", fontsize=10)
    ax.set_ylabel("购买率（%）")
    ax.set_ylim(0, 31)
    ax.tick_params(axis="x", rotation=45, labelsize=8)

    v = (df.groupby("VisitorType", observed=True)["Revenue"].agg(["size", "mean"])
         .reindex(["Returning_Visitor", "New_Visitor"]))
    ax = axes[1]
    bars = ax.bar(["回访者", "新访客"], v["mean"].values * 100, color=[C_NO, C_BUY], width=0.5)
    for b, val, n in zip(bars, v["mean"].values * 100, v["size"].values):
        ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.1f}%\nn={n:,}", ha="center", va="bottom", fontsize=8)
    ax.set_title("按访客类型购买率", fontsize=10)
    ax.set_ylim(0, 30)

    w = df.groupby("Weekend", observed=True)["Revenue"].agg(["size", "mean"])
    ax = axes[2]
    bars = ax.bar(["工作日", "周末"], w["mean"].values * 100, color=[C_NO, C_BUY], width=0.5)
    for b, val, n in zip(bars, w["mean"].values * 100, w["size"].values):
        ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.1f}%\nn={n:,}", ha="center", va="bottom", fontsize=8)
    ax.set_title("按是否周末购买率", fontsize=10)
    ax.set_ylim(0, 25)

    fig.tight_layout()
    save(fig, "fig6_分类变量购买率.png")


def fig_pagevalues(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    share = df.groupby("Revenue", observed=True)["PageValues"].apply(lambda s: (s == 0).mean() * 100)
    bars = ax.bar(["未购买", "购买"], share.values, color=[C_NO, C_BUY], width=0.5)
    for b, v in zip(bars, share.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("PageValues = 0 的比例（%）")
    ax.set_title("PageValues 为零的比例", fontsize=10)

    ax = axes[1]
    nz = df[df["PageValues"] > 0]
    for flag, color, label in [(False, C_NO, "未购买"), (True, C_BUY, "购买")]:
        s = np.log1p(nz.loc[nz["Revenue"] == flag, "PageValues"])
        ax.hist(s, bins=40, alpha=0.65, color=color, label=label)
    ax.set_xlabel("log(1+PageValues)（仅非零）")
    ax.set_title("PageValues 非零部分的分布", fontsize=10)
    ax.legend(fontsize=8)

    fig.tight_layout()
    save(fig, "fig7_PageValues.png")


def fig_traffic(df):
    g = (df.groupby("TrafficType", observed=True)[TARGET]
         .agg(条数="size", 购买率="mean").sort_values("条数"))
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    labels = [str(i) for i in g.index]
    bars = ax.barh(labels, g["购买率"] * 100, color=C_BUY, height=0.62)
    for b, rate, n in zip(bars, g["购买率"] * 100, g["条数"]):
        ax.text(rate + 0.4, b.get_y() + b.get_height() / 2,
                f"{rate:.1f}%  n={int(n):,}", va="center", fontsize=7)
    base = df[TARGET].mean() * 100
    ax.axvline(base, color="#666", ls="--", lw=1)
    ax.text(base, len(g) - 0.35, f" 全体 {base:.1f}%", color="#666", fontsize=7, va="top")
    ax.set_xlim(0, (g["购买率"] * 100).max() * 1.3)
    ax.set_xlabel("购买率（%）")
    ax.set_title("TrafficType 购买率（按会话数从大到小）", fontsize=10)
    ax.text(0.99, 0.02, "拟合集中占比 <1% 的类别由 features.py 合并为 __rare__",
            transform=ax.transAxes, ha="right", fontsize=7, color="#666")
    ax.tick_params(labelsize=8)
    save(fig, "fig8_TrafficType购买率.png")


def fig_hist_normal(df):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8))
    for ax, col in zip(axes.ravel(), BROWSE):
        s = df[col].astype(float)
        ax.hist(s, bins=60, density=True, color=C_MID,
                edgecolor="white", linewidth=0.2)
        xs = np.linspace(s.min(), s.max(), 400)
        ax.plot(xs, stats.norm.pdf(xs, s.mean(), s.std()), color="#C0504D", lw=1.4)
        ax.set_title(f"{col}\n偏度 {s.skew():.2f}  超额峰度 {s.kurt():.2f}", fontsize=8.5)
        ax.tick_params(labelsize=7)
    fig.suptitle("原始分布 vs 同均值同方差的正态分布（红线）", fontsize=12)
    fig.tight_layout()
    save(fig, "fig9_厚尾_直方图与正态.png")


def fig_qq(df):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8))
    for ax, col in zip(axes.ravel(), BROWSE):
        stats.probplot(df[col].astype(float).to_numpy(), dist="norm", plot=ax)
        ax.get_lines()[0].set(markersize=2, alpha=0.45)
        ax.get_lines()[1].set(color="#C0504D", lw=1.2)
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("理论分位数（正态）", fontsize=8)
        ax.set_ylabel("样本分位数", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle("正态 QQ 图：两端偏离直线 = 厚尾", fontsize=12)
    fig.tight_layout()
    save(fig, "fig10_厚尾_QQ图.png")


def grouped_table(df):
    rows = []
    for col in BROWSE:
        g = df.groupby(TARGET, observed=True)[col]
        med, mean = g.median(), g.mean()
        rows.append({
            "指标": col,
            "未购买_中位数": med[False], "购买_中位数": med[True],
            "中位数比": med[True] / med[False] if med[False] else np.nan,
            "未购买_均值": mean[False], "购买_均值": mean[True],
        })
    return pd.DataFrame(rows).round(2)


def write_grouped_csv(df):
    path = OUT / "六项指标_分组对比.csv"
    grouped_table(df).to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  {path.name}")


def fig_grouped(df):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6))
    for ax, col in zip(axes.ravel(), BROWSE):
        data = [np.log1p(df.loc[df[TARGET] == flag, col].to_numpy())
                for flag in (False, True)]
        bp = ax.boxplot(data, tick_labels=["未购买", "购买"], patch_artist=True,
                        widths=0.5, medianprops={"color": "#333", "linewidth": 1})
        for patch, color in zip(bp["boxes"], [C_NO, C_BUY]):
            patch.set_facecolor(color)
            patch.set_edgecolor("#666")
        ax.set_title(col, fontsize=9)
        ax.tick_params(labelsize=8)
    fig.suptitle("六项浏览指标按购买状态分组（log1p 尺度）", fontsize=12)
    fig.tight_layout()
    save(fig, "fig11_六项指标_分组箱线.png")


def fig_scatter(df):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    for ax, log in zip(axes, [False, True]):
        for flag, color, label in [(False, C_NO, "未购买"), (True, C_BUY, "购买")]:
            sub = df[df[TARGET] == flag]
            x = np.log1p(sub["ProductRelated"]) if log else sub["ProductRelated"]
            y = (np.log1p(sub["ProductRelated_Duration"]) if log
                 else sub["ProductRelated_Duration"])
            ax.scatter(x, y, s=5, alpha=0.3, color=color, label=label, linewidths=0)
        ax.set_xlabel("ProductRelated" + ("（log1p）" if log else ""), fontsize=9)
        ax.set_ylabel("ProductRelated_Duration" + ("（log1p）" if log else ""), fontsize=9)
        ax.set_title("原始尺度" if not log else "log1p 尺度", fontsize=10)
        ax.legend(fontsize=8, markerscale=3)
        ax.tick_params(labelsize=8)
    fig.suptitle("商品页计数与停留时长：原始 vs log1p", fontsize=12)
    fig.tight_layout()
    save(fig, "fig12_页面数与时长的关系.png")


def write_summary(df):
    lines = []
    add = lines.append
    add(f"EDA 样本（main 的 train+val）：{len(df):,} 行，购买率 {df[TARGET].mean():.2%}"
        f"（正例 {int(df[TARGET].sum()):,} 条）")
    add("")

    add("一、六项浏览指标（全体）")
    overall = (df[BROWSE].describe(percentiles=[0.5, 0.9, 0.99]).T
               .assign(零值占比=lambda d: df[BROWSE].eq(0).mean() * 100,
                       偏度=lambda d: df[BROWSE].skew(),
                       超额峰度=lambda d: df[BROWSE].kurt()))
    add(overall[["mean", "50%", "90%", "99%", "max",
                 "零值占比", "偏度", "超额峰度"]].round(2).to_string())
    add("")

    add("二、买家 vs 未买家（六项浏览指标；中位数比 = 购买 / 未购买）")
    add(grouped_table(df).to_string(index=False))
    add("")

    add("三、分类变量购买率")
    for col in ["Month", "VisitorType", "Weekend", "TrafficType"]:
        g = df.groupby(col, observed=True)[TARGET].agg(条数="size", 购买率="mean")
        if col == "Month":
            g = g.reindex(MONTHS)
        else:
            g = g.sort_values("条数", ascending=False)
        add(f"-- {col}")
        add(g.assign(购买率=lambda d: (d["购买率"] * 100).round(2)).to_string())
        if col == "TrafficType":
            add(f"（样本内 {df['TrafficType'].nunique()} 类；"
                "<1% 的类别由 features.py 在训练内合并）")
        add("")

    add("四、PageValues 与 Revenue")
    add(df.groupby(TARGET, observed=True)["PageValues"]
        .agg(条数="size", 中位数="median", 均值="mean",
             零值占比=lambda s: (s == 0).mean() * 100)
        .round(2).to_string())
    add("")

    add("五、相关系数（含 Revenue）")
    cols = BROWSE + [TARGET]
    add("-- Pearson")
    add(df[cols].astype(float).corr().round(3).to_string())
    add("-- Spearman")
    add(df[cols].astype(float).corr(method="spearman").round(3).to_string())
    add("")

    add("六、厚尾与极值")
    tail = df[BROWSE].agg(["skew", "kurt"]).T
    tail.columns = ["偏度", "超额峰度"]
    add(tail.round(2).to_string())
    add("最大值 / P99：")
    ratio = (df[BROWSE].max() / df[BROWSE].quantile(0.99)).round(1)
    for col in BROWSE:
        add(f"  {col}: {ratio[col]} 倍")
    add("")

    add("七、时间顺序与图表自查")
    add("- 数据只有 Month，没有日期；不做趋势与季节性分析，"
        "只报告样本内的月份差异，不得外推为全年规律。")
    add("- 图的自查三问：①柱状图纵轴均从 0 开始；②全部为单纵轴；"
        "③覆盖数据中出现的全部 10 个月，未挑选区间。")
    n_feb = int((df["Month"] == "Feb").sum())
    n_feb_pos = int(df.loc[df["Month"] == "Feb", TARGET].sum())
    add(f"- 柱状图标 n 为会话数；Feb 仅 {n_feb} 条、正例 {n_feb_pos} 条，其购买率不作解释。")
    add("- 六项指标分组对比见 六项指标_分组对比.csv 与 fig11；"
        "厚尾证据见 fig9、fig10，非线性见 fig12。")
    add("")
    add("附：图表清单")
    add("fig1 目标变量 | fig2/fig3 六项分布（原始/log1p）| fig4 零值占比 | "
        "fig5 相关矩阵 | fig6 分类购买率 | fig7 PageValues | fig8 TrafficType | "
        "fig9 直方图 vs 正态 | fig10 QQ 图 | fig11 分组箱线 | fig12 计数–时长散点")

    path = OUT / "EDA摘要.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  {path.name}")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    OUT.mkdir(parents=True, exist_ok=True)
    parts = [pd.read_csv(config.DEV_DIR / "main" / f"{s}.csv")
             for s in ("train", "val")]
    df = pd.concat(parts, ignore_index=True)
    split = pd.read_csv(config.SPLIT_PATH)

    print(f"读入 {len(df):,} 行")
    print("第一步：表结构")
    write_table_structure(df, split, config.RAW_PATH)

    if "--audit-only" in sys.argv:
        print(f"\n审计结果写入 {OUT}")
        return

    print("输出：")
    fig_target(df)
    fig_dist(df, log=False)
    fig_dist(df, log=True)
    fig_zero(df)
    fig_corr(df)
    fig_category(df)
    fig_pagevalues(df)
    fig_traffic(df)
    fig_hist_normal(df)
    fig_qq(df)
    write_grouped_csv(df)
    fig_grouped(df)
    fig_scatter(df)
    write_summary(df)
    print(f"\n全部写入 {OUT}")


if __name__ == "__main__":
    main()
