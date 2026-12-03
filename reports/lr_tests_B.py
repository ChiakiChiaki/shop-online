# B：样本内 LR 检验（手册 3.1）：train+val，quad vs base、extended vs quad，两项 Holm 调整。
# 不读 test。结果见 reports/LR检验结果_B.md。
#
# 在仓库根目录、锁定环境中运行（第二个参数可选：给出 refit 模型目录时同时核对系数）：
#     PYTHONPATH=. .venv/bin/python reports/lr_tests_B.py artifacts
#
# 正式 evaluate 的代码打了标签 eval-185c885c5676；冻结后 main 上的修复会让 src/ 源码哈希
# 与冻结方案不同，这是预期的，脚本只报告是否一致，不因此停止。
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config, run_all
from src.features import fit_features, transform
from src.models.logistic import MAXITER, TOL, fit_logistic, holm_adjust, lr_test

plan = json.loads(Path("configs/frozen.json").read_text(encoding="utf-8"))
source = run_all.source_sha256()
print(f"src/ 源码哈希 {source[:12]}…，"
      + ("与冻结方案一致" if source == plan["source_sha256"]
         else f"与冻结方案 {plan['source_sha256'][:12]}… 不同（冻结后有修复；正式代码见标签 eval-185c885c5676）"))
artifacts = Path(sys.argv[1]) if len(sys.argv) > 1 else None

rows, checks = [], []
for cfg in config.CONFIGS:
    # 与 run_all.run_refit 相同的 train+val 拼接方式
    tv = pd.concat([run_all.load_dev(cfg, "train"), run_all.load_dev(cfg, "val")], ignore_index=True)
    y = tv["Revenue"].astype(int).to_numpy()
    fitted = fit_features(tv, config=cfg)
    fits = {}
    for m in ("base", "quad", "extended"):
        params = plan["configs"][cfg]["models"][m]["params"]
        assert params == {"maxiter": MAXITER, "tol": TOL}
        fits[m] = fit_logistic(transform(tv, fitted, m, include_intercept=True), y, m,
                               maxiter=params["maxiter"], tol=params["tol"])
        f = fits[m]
        checks.append({"config": cfg, "model": m, "converged": f.converged, "retried": f.retried,
                       "full_rank": f.full_rank, "n_obs": f.n_obs, "llf": float(f.result.llf)})
        if artifacts is not None:  # 与正式 refit 保存的模型系数核对
            refit = joblib.load(artifacts / cfg / "models" / f"{m}.joblib")
            same_names = list(refit.exog_names) == list(f.result.model.exog_names)
            checks[-1]["max_abs_coef_diff_vs_refit"] = (
                float(np.max(np.abs(np.asarray(refit.coef) - np.asarray(f.result.params))))
                if same_names else float("nan"))
    tests = [("quad vs base", lr_test(fits["quad"], fits["base"])),
             ("extended vs quad", lr_test(fits["extended"], fits["quad"]))]
    adj = holm_adjust([t["p_value_raw"] for _, t in tests])
    for (name, t), p_holm in zip(tests, adj):
        rows.append({"config": cfg, "test": name, "status": t["status"], "reason": t["reason"],
                     "n_obs": t["n_obs"], "df": t["df"], "lr_stat": t["lr_stat"],
                     "p_raw": t["p_value_raw"], "p_holm": p_holm})

pd.set_option("display.width", 200)
print(pd.DataFrame(checks).to_string(index=False))
print()
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.6g}"))
print(json.dumps(rows, ensure_ascii=False))
