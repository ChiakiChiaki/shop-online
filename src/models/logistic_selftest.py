# -*- coding: utf-8 -*-
"""B：lr_test 前提核验与未见 TrafficType 编码的反例测试（只用合成数据）。

用法：
    python -m src.models.logistic_selftest

不读任何数据文件。任一项失败时退出码为 1。
"""
from __future__ import annotations

import dataclasses
import math
import sys

import numpy as np
import pandas as pd

from ..features import RARE_COLUMN, RARE_LABEL, fit_features, transform, unseen_report
from .logistic import LR_NOT_ESTIMABLE, LR_OK, fit_logistic, holm_adjust, lr_test

RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"  [{'通过' if ok else '失败'}] {name}{'：' + detail if detail else ''}")


def synthetic(n: int = 600, seed: int = 0, traffic=None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "Administrative": rng.poisson(2, n),
            "Administrative_Duration": rng.exponential(60, n),
            "Informational": rng.poisson(1, n),
            "Informational_Duration": rng.exponential(30, n),
            "ProductRelated": rng.poisson(20, n) + 1,
            "ProductRelated_Duration": rng.exponential(800, n) * (rng.random(n) > 0.1),
            "Month": rng.choice(["May", "Nov", "Mar"], n),
            "Weekend": rng.choice([False, True], n),
            "TrafficType": rng.choice([1, 2, 3], n) if traffic is None else traffic(rng, n),
            "VisitorType": rng.choice(["Returning_Visitor", "New_Visitor"], n),
        }
    )
    logit = -2.0 + 0.002 * df["ProductRelated_Duration"] / 10
    df["Revenue"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def lr_cases() -> None:
    print("lr_test 前提核验")
    df = synthetic()
    y = df["Revenue"].to_numpy()
    fitted = fit_features(df, config="main")
    X_base = transform(df, fitted, "base", include_intercept=True)
    X_quad = transform(df, fitted, "quad", include_intercept=True)
    base, quad = fit_logistic(X_base, y, "base"), fit_logistic(X_quad, y, "quad")
    check("合成数据上 base、quad 正常收敛且满秩",
          base.ok and quad.ok and base.full_rank and quad.full_rank,
          f"base: {base.error or 'ok'}; quad: {quad.error or 'ok'}")

    res = lr_test(quad, base)
    check("正常嵌套：返回 ok 和有限 p 值",
          res["status"] == LR_OK and math.isfinite(res["p_value_raw"]) and res["df"] == 1,
          f"status={res['status']}, df={res['df']}")

    for label, (which, changes, key) in (
        ("reduced 标为未收敛", ("reduced", {"converged": False}, "reduced 模型未正常收敛")),
        ("full 标为未收敛", ("full", {"converged": False}, "full 模型未正常收敛")),
        ("full 标为秩不足", ("full", {"full_rank": False}, "full 模型设计矩阵秩不足")),
    ):
        f = dataclasses.replace(quad, **changes) if which == "full" else quad
        r = dataclasses.replace(base, **changes) if which == "reduced" else base
        res = lr_test(f, r)
        check(f"{label}：不可估计、不给 p 值",
              res["status"] == LR_NOT_ESTIMABLE and math.isnan(res["p_value_raw"])
              and res["reason"].startswith(key), res["reason"])

    # 共同列取值不同：reduced 用另一份拟合集学到的标准化参数编码，列名相同、样本相同。
    other = fit_features(synthetic(seed=1), config="main")
    X_base_other = transform(df, other, "base", include_intercept=True)
    same_cols = list(X_base_other.columns) == list(X_base.columns)
    res = lr_test(quad, fit_logistic(X_base_other, y, "base"))
    check("列名相同但共同列数值不同（不同编码）：不可估计",
          same_cols and res["status"] == LR_NOT_ESTIMABLE and math.isnan(res["p_value_raw"])
          and "共同列" in res["reason"],
          res["reason"])

    # 行顺序不同：reduced 打乱行（y 跟着打乱），各列取值集合相同但行不对应。
    perm = np.random.default_rng(2).permutation(len(df))
    res = lr_test(quad, fit_logistic(X_base.iloc[perm], y[perm], "base"))
    check("行顺序不同：不可估计",
          res["status"] == LR_NOT_ESTIMABLE and "行" in res["reason"], res["reason"])

    # 行被打乱后重置行标签：行标签相同，但行不对应，应由因变量或共同列核对拦下。
    res = lr_test(quad, fit_logistic(X_base.iloc[perm].reset_index(drop=True), y[perm], "base"))
    check("打乱后重置行标签：不可估计", res["status"] == LR_NOT_ESTIMABLE, res["reason"])

    # 不嵌套：reduced 多出 full 没有的列。
    res = lr_test(base, quad)
    check("full/reduced 颠倒（不嵌套）：不可估计",
          res["status"] == LR_NOT_ESTIMABLE and "full 模型没有的列" in res["reason"], res["reason"])

    adj = holm_adjust([0.01, float("nan")])
    check("Holm 调整保留不可估计项的 NaN", math.isnan(adj[1]) and math.isfinite(adj[0]))


def unseen_cases() -> None:
    print("未见 TrafficType 编码")
    # 拟合集只有 TrafficType=2 和 3，各占一半：没有稀有水平。
    no_rare = synthetic(traffic=lambda rng, n: rng.choice([2, 3], n))
    fitted = fit_features(no_rare, config="main")
    new = no_rare.head(2).copy()
    new["TrafficType"] = [999, 2]
    X = transform(new, fitted, "background")
    traffic_cols = [c for c in X.columns if c.startswith("TrafficType_")]
    check("无稀有水平时不建 rare 列，预测列与拟合列相同",
          RARE_COLUMN not in X.columns
          and list(X.columns) == list(transform(no_rare, fitted, "background").columns))
    check("无稀有水平时 999 与基线 2 编码相同",
          X.iloc[0][traffic_cols].equals(X.iloc[1][traffic_cols]))
    rep = unseen_report(new, fitted).set_index("variable").loc["TrafficType"]
    check("unseen_report 写明映射为 rare 但无 rare 列可估计",
          rep["n_rows_unseen"] == 1 and RARE_LABEL in rep["handling"] and "无" in rep["handling"],
          rep["handling"])
    info = fitted.to_dict()["traffic"]
    check("to_dict 记录 rare 不可估计", info["rare_estimable"] is False and info["rare_column"] is None)

    # 对照：拟合集有稀有水平（TrafficType=7 占比 < 1%）时，999 进 rare 列。
    with_rare = synthetic(traffic=lambda rng, n: np.r_[rng.choice([2, 3], n - 2), [7, 7]])
    fitted_r = fit_features(with_rare, config="main")
    X_r = transform(new, fitted_r, "background")
    check("有稀有水平时 999 编入 rare 列",
          RARE_COLUMN in X_r.columns and X_r.iloc[0][RARE_COLUMN] == 1.0
          and X_r.iloc[1][RARE_COLUMN] == 0.0)
    rep_r = unseen_report(new, fitted_r).set_index("variable").loc["TrafficType"]
    check("有稀有水平时 unseen_report 写明由 rare 列编码", RARE_COLUMN in rep_r["handling"],
          rep_r["handling"])


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    lr_cases()
    unseen_cases()
    n_fail = RESULTS.count(False)
    print(f"\n共 {len(RESULTS)} 项，失败 {n_fail} 项")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
