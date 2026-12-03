# -*- coding: utf-8 -*-
"""全组共用配置。

路径、切分种子与三种数据配置固定在这里；D 负责落盘，其他人只读。
数据文件契约见手册 6.1.1。
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_PATH = DATA_DIR / "raw" / "online_shoppers_intention.csv"
SPLIT_PATH = DATA_DIR / "split_index.csv"
SPLIT_HASH_PATH = DATA_DIR / "split_index.sha256"
# A 登记的三份 test 文件哈希（sha256sum 格式：<hex>  data/restricted/test_<config>.csv）。
TEST_HASH_PATH = DATA_DIR / "restricted_test.sha256"
DEV_DIR = DATA_DIR / "dev"
RESTRICTED_DIR = DATA_DIR / "restricted"

CONFIGS = ("main", "keep_dup", "keep_other")
CONFIG_DESC = {
    "main": "每组首行，排除 Other",
    "keep_dup": "保留全部行，排除 Other",
    "keep_other": "每组首行，保留 Other",
}

# 切分：先 20% test，再从余下 25% val；只在生成 split_index.csv 时使用一次。
SPLIT_RATIO = (0.6, 0.2, 0.2)
SEED = 20261115

# features.py 使用：TrafficType 拟合集频数 < 1% 合并为 __rare__。
TRAFFIC_MIN_SHARE = 0.01

# 比较口径：log loss 最小有意义差异。
MIN_MEANINGFUL_DIFF = 0.005

# ---------------------------------------------------------------------------
# 以下为 D 的评估与输出配置（手册 4、5、6.1、7）。
# ---------------------------------------------------------------------------

# 输出目录：preds/val 由各模型负责人写；preds/test、artifacts、output 只由 D 写。
PREDS_DIR = PROJECT_ROOT / "preds"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
OUTPUT_DIR = PROJECT_ROOT / "output"
TEST_ACCESS_LOG = OUTPUT_DIR / "test_access.log"

# 手册 4.1：概率截断，自然对数平均二元 log loss。
PROB_CLIP = 1e-15

# 手册 4.1：主边际 δ 及两档敏感性边际，三者全部报告。
MARGINS = (0.0025, MIN_MEANINGFUL_DIFF, 0.01)

# 手册 4.4：配对 Bootstrap 次数与种子（与切分种子 SEED 不同）。
BOOT_N = 20_000
BOOT_SEED = 20261116

# 手册 1.2：九类模型标识（预测文件名为 <model>.csv）。
MODELS = (
    "background", "base", "quad", "extended",
    "pca_selected", "ridge", "lasso", "rf", "gbdt",
)
# 辅助/检查用模型（手册 1.2 末段）。
AUX_MODELS = ("pca_k3", "pca_k6")

# 手册 1.2 / 4.3：八项主要比较，(参照, 新模型)；Δ = LogLoss(参照) − LogLoss(新)。
# 模型失败也不从这里删除，Bonferroni 分母固定为 len(PRIMARY_COMPARISONS)。
PRIMARY_COMPARISONS = (
    ("background", "base"),
    ("base", "quad"),
    ("quad", "extended"),
    ("base", "pca_selected"),
    ("extended", "ridge"),
    ("extended", "lasso"),
    ("extended", "rf"),
    ("extended", "gbdt"),
)
# 手册 1.2：辅助比较三项，只报 95% 区间。
AUX_COMPARISONS = (
    ("base", "pca_k3"),
    ("base", "rf"),
    ("base", "gbdt"),
)
# 手册 3.3：pca_k6 对 base 不做损失比较，只做逐 id 预测一致性检查。
CONSISTENCY_CHECKS = (("base", "pca_k6"),)
CONSISTENCY_TOL = 1e-5
# 用 PCA 非劣判据（L > −δ）额外判读的新模型。
NONINFERIORITY_MODELS = ("pca_selected", "pca_k3")

# 手册 4.3、8：只有主分析配置做 Bonferroni；两项数据敏感性只报 95% 区间。
PRIMARY_CONFIG = "main"

# 手册 6.1.1：各开发文件的固定人数，check 阶段逐一断言。
EXPECTED_SPLIT_ROWS = 12_330
EXPECTED_DEV_ROWS = {
    ("main", "train"): 7_276, ("main", "val"): 2_440,
    ("keep_dup", "train"): 7_343, ("keep_dup", "val"): 2_452,
    ("keep_other", "train"): 7_327, ("keep_other", "val"): 2_454,
}

EXPECTED_TEST_ROWS = {"main": 2_408, "keep_dup": 2_450, "keep_other": 2_424}

# 手册 4.5：校准图（验证集十分位边界，冻结后原样用于 test）。
CALIBRATION_MODELS = ("base", "rf", "gbdt")
CALIBRATION_BINS = 10

# 手册 6.2：同阶段 extended / ridge / lasso 必须使用同一设计矩阵。
SHARED_MATRIX_MODELS = ("extended", "ridge", "lasso")

# 冻结方案文件（方案冻结时由 D 生成，全员核对）。
FROZEN_PLAN_PATH = PROJECT_ROOT / "configs" / "frozen.json"

# refit 注册表：模型 → 提供 refit(cfg, train_val_df, params, model) 的模块。
# B/C 的模块就绪后在此登记；未登记的模型在 refit 时记为 failed，不缩小比较分母。
MODEL_REFIT_MODULES = {
    "background": "src.models.logistic",
    "base": "src.models.logistic",
    "quad": "src.models.logistic",
    "extended": "src.models.logistic",
    "pca_selected": "src.models.pca_shrink",
    "pca_k3": "src.models.pca_shrink",
    "pca_k6": "src.models.pca_shrink",
    "ridge": "src.models.pca_shrink",
    "lasso": "src.models.pca_shrink",
    "rf": "src.models.trees",
    "gbdt": "src.models.trees",
}
# 由 D 的树模块产出、需要核验特征来源的模型。
D_TREE_MODELS = ("rf", "gbdt")
