# -*- coding: utf-8 -*-
"""数据准备：原始行切分、按配置筛行、导出开发与受限文件。

不做特征变换：log1p、编码、标准化、PCA、频数合并全部归 features.py。

运行：
    python -I src/clean.py

产出：
    data/split_index.csv                  id, group_id, split（全部原始行）
    data/split_index.sha256               切分哈希
    data/dev/<config>/{train,val}.csv     模型开发只读
    data/restricted/test_<config>.csv     D 评估入口读取
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

LABELS = ("train", "val", "test")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw():
    df = pd.read_csv(config.RAW_PATH)
    for col in ("Weekend", "Revenue"):
        df[col] = df[col].astype(str).str.upper().map({"TRUE": True, "FALSE": False})
    df.insert(0, "id", np.arange(len(df)))
    fields = [c for c in df.columns if c != "id"]

    # 预测字段完全相同的行归为一组，组内最小 id 作 group_id。
    # 这样即使标签冲突，也不会被分到不同集合。
    feats = [c for c in fields if c != "Revenue"]
    df = df.assign(group_id=df.groupby(feats, sort=False)["id"].transform("min"))
    cols = ["id", "group_id"] + fields
    return df[cols], fields


def label_conflicts(df):
    """预测字段相同但 Revenue 不同的重复组。

    返回（冲突组数, 涉及行数, 涉及的 id 列表），只用于审计报告，
    不改变分组和切分。
    """
    n_labels = df.groupby("group_id", sort=False)["Revenue"].transform("nunique")
    hit = df.loc[n_labels > 1, ["group_id", "id"]]
    return (int(hit["group_id"].nunique()), int(len(hit)),
            sorted(int(i) for i in hit["id"]))


def assign_split(df):
    """唯一重复组表上按 Revenue 分层，按行数配额整组分配（组不拆散）：
    先留该层行数的 20% 作 test，再从余下行数中留 25% 作 val。"""
    groups = (df.groupby("group_id", sort=False)
              .agg(n=("id", "size"), Revenue=("Revenue", "first"))
              .reset_index())
    rng = np.random.RandomState(config.SEED)
    mapping = {}

    for _, part in groups.groupby("Revenue", sort=False):
        part = part.sample(frac=1.0, random_state=rng).reset_index(drop=True)
        total = int(part["n"].sum())

        n_test = int(round(config.SPLIT_RATIO[2] * total))
        test_mask = part["n"].cumsum() <= n_test
        if len(part) and not test_mask.any():
            test_mask.iloc[0] = True
        rest = part.loc[~test_mask].reset_index(drop=True)

        n_val = int(round(0.25 * int(rest["n"].sum())))
        val_mask = rest["n"].cumsum() <= n_val
        if len(rest) and n_val > 0 and not val_mask.any():
            val_mask.iloc[0] = True

        for idx in part.index[test_mask]:
            mapping[part.loc[idx, "group_id"]] = "test"
        for idx in rest.index[val_mask]:
            mapping[rest.loc[idx, "group_id"]] = "val"
        for idx in rest.index[~val_mask]:
            mapping[rest.loc[idx, "group_id"]] = "train"

    out = df.assign(split=df["group_id"].map(mapping))
    assert out["split"].notna().all()
    assert out.groupby("group_id")["split"].nunique().max() == 1
    return out


def filter_config(df, cfg):
    """main: 每组首行、排除 Other；keep_dup: 全部行、排除 Other；keep_other: 每组首行、保留 Other。"""
    if cfg == "keep_dup":
        out = df
    else:
        out = df[df["id"] == df["group_id"]]
    if cfg != "keep_other":
        out = out[out["VisitorType"] != "Other"]
    return out


def export_config(df, cfg, fields):
    cols = ["id", "group_id"] + fields
    for split in ("train", "val"):
        path = config.DEV_DIR / cfg / f"{split}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        df.loc[df["split"] == split, cols].to_csv(
            path, index=False, encoding="utf-8", lineterminator="\n")

    path = config.RESTRICTED_DIR / f"test_{cfg}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.loc[df["split"] == "test", cols].to_csv(
        path, index=False, encoding="utf-8", lineterminator="\n")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if not config.RAW_PATH.exists():
        sys.exit(f"找不到原始数据：{config.RAW_PATH}")

    raw, fields = load_raw()
    print(f"原始：{len(raw):,} 行 × {len(fields)} 列，购买率 {raw['Revenue'].mean():.2%}")

    n_conf, n_rows, conf_ids = label_conflicts(raw)
    print(f"预测字段相同但标签冲突：{n_conf} 组 / {n_rows} 行")
    if conf_ids:
        print(f"  涉及 id：{conf_ids}")

    raw = assign_split(raw)
    split_out = raw[["id", "group_id", "split"]]
    split_out.to_csv(config.SPLIT_PATH, index=False, encoding="utf-8",
                     lineterminator="\n")
    digest = sha256(config.SPLIT_PATH)
    config.SPLIT_HASH_PATH.write_bytes((digest + "\n").encode("utf-8"))

    print(f"\ncut：原始 {len(raw):,} 行，{raw['group_id'].nunique():,} 组")
    tab = pd.crosstab(raw["split"], raw["Revenue"]).reindex(list(LABELS))
    tab.columns = ["未购买", "购买"]
    tab["合计"] = tab.sum(axis=1)
    tab["购买率"] = (tab["购买"] / tab["合计"] * 100).round(2)
    print(tab.to_string())

    for cfg in config.CONFIGS:
        df = filter_config(raw, cfg)
        assert df["split"].isin(LABELS).all()
        export_config(df, cfg, fields)
        print(f"\n[{cfg}] {len(df):,} 行，购买率 {df['Revenue'].mean():.2%}")
        print(df.groupby("split").size().reindex(list(LABELS)).to_string())

    print("\n已写出：")
    print(f"  {config.SPLIT_PATH}  sha256 {digest}")
    print(f"  {config.DEV_DIR}/<config>/{{train,val}}.csv")
    print(f"  {config.RESTRICTED_DIR}/test_<config>.csv")
    print("\n哈希变了 = 所有人必须重跑。")


if __name__ == "__main__":
    main()
