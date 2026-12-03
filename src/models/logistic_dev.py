# -*- coding: utf-8 -*-
"""B：无惩罚 Logistic 的开发阶段预测与选参记录（只读 data/dev）。

在 train 上拟合 background/base/quad/extended，对 val 预测，写出
``preds/val/<config>/<model>.csv`` 与同名 ``.json`` 选参记录（字段约定见
``run_all`` 模块说明）。Logistic 无超参数搜索，``params`` 只有统一的
``maxiter``/``tol``，与 ``logistic.refit`` 读取的键一致。

用法：
    python -m src.models.logistic_dev                 # 三配置 × 四模型，写入 preds/val
    python -m src.models.logistic_dev --out DIR       # 写到别处（核对用，不覆盖已提交预测）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import statsmodels

from .. import config, run_all
from ..features import (
    columns_sha256,
    design_sha256,
    fit_features,
    transform,
)
from .logistic import (
    MAXITER,
    REFIT_METHOD,
    REFIT_MODELS,
    RETRY_MAXITER,
    TOL,
    fit_logistic,
    predict_proba,
)

SELECTION_RULE = "无惩罚 Logistic 无超参数搜索；按手册统一设定直接拟合"
PRED_FLOAT_FORMAT = run_all.PRED_FLOAT_FORMAT
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "preds" / "val"


def build_one(cfg: str, model: str, train, val, fitted):
    """返回 (val 预测表或 None, 选参记录)。"""
    params = {"maxiter": MAXITER, "tol": TOL}
    X_train = transform(train, fitted, model, include_intercept=True)
    X_val = transform(val, fitted, model, include_intercept=True)
    fit = fit_logistic(X_train, train["Revenue"].astype(int).to_numpy(),
                       design=model, maxiter=MAXITER, tol=TOL,
                       retry_maxiter=RETRY_MAXITER)
    X_hash = transform(train, fitted, model, include_intercept=False)
    record = {
        "config": cfg,
        "model": model,
        "status": "ok",
        "params": params,
        "feature_source": "features.py",
        "columns": list(X_hash.columns),
        "columns_sha256": columns_sha256(X_hash),
        "retried": bool(fit.retried),
        "selection": {
            "rule": SELECTION_RULE,
            "grid_size": 0,
            "n_failed": 0,
            "fixed_params": {"method": REFIT_METHOD, "retry_maxiter": RETRY_MAXITER},
            "candidates": [],
        },
        "library": {"statsmodels": statsmodels.__version__},
    }
    if model == "extended":
        record["design_sha256"] = design_sha256(X_hash)
    if fit.result is None or not fit.converged or not fit.full_rank:
        record["status"] = "failed"
        record["reason"] = fit.error or ("设计矩阵秩不足" if not fit.full_rank else "未收敛")
        return None, record
    p = predict_proba(fit, X_val)
    pred = val[["id"]].copy()
    pred["p"] = p
    return pred, record


def run_dev(configs, models, out_dir: Path) -> None:
    for cfg in configs:
        train, val = run_all.load_dev(cfg, "train"), run_all.load_dev(cfg, "val")
        fitted = fit_features(train, config=cfg)
        pred_dir = out_dir / cfg
        pred_dir.mkdir(parents=True, exist_ok=True)
        for model in models:
            csv, rec_path = pred_dir / f"{model}.csv", pred_dir / f"{model}.json"
            for old in (csv, rec_path):
                old.unlink(missing_ok=True)
            pred, record = build_one(cfg, model, train, val, fitted)
            if pred is not None:
                pred.to_csv(csv, index=False, float_format=PRED_FLOAT_FORMAT)
                record["pred_sha256"] = run_all.sha256_file(csv)
            rec_path.write_text(json.dumps(record, ensure_ascii=False, indent=2),
                                encoding="utf-8")
            print(f"[{cfg}/{model}] {record['status']}  retried={record['retried']}")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="Logistic 开发阶段预测（只读 data/dev）")
    parser.add_argument("--configs", nargs="+", default=list(config.CONFIGS),
                        choices=list(config.CONFIGS))
    parser.add_argument("--models", nargs="+", default=list(REFIT_MODELS),
                        choices=list(REFIT_MODELS))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    run_dev(args.configs, args.models, args.out)


if __name__ == "__main__":
    main()
