# 网站会话浏览行为与购买识别：分析代码与数据切分

本仓库是课程论文《网站会话浏览行为与购买识别——Logistic 回归、降维、正则化与树模型的统一比较》的复现材料。

## 内容

- `src/`：数据清洗、切分、特征变换、各模型与统一评估入口
- `configs/frozen.json`：正式评估的参数、数据与预测哈希
- `data/`：原始数据、切分索引、开发文件与测试切分
- `reports/lr_tests_B.py`：似然比检验辅助分析
- `requirements.txt`：Python 依赖

## 数据来源

UCI Machine Learning Repository, Dataset 468, Online Shoppers Purchasing Intention（Sakar et al., 2019）。数据使用遵循 UCI 数据集页面所列许可；公开或再分发时请注明来源与许可。`data/raw/` 为原始文件，其余为按固定种子生成的切分。

## 环境

Python 3.11，依赖见 `requirements.txt`。

## 复现

```bash
uv venv --python 3.11 .venv
uv pip install -r requirements.txt
PYTHONPATH=. .venv/bin/python -m src.selfcheck
PYTHONPATH=. .venv/bin/python -m src.run_all --stage check
PYTHONPATH=. .venv/bin/python -m src.run_all --stage refit
PYTHONPATH=. .venv/bin/python -m src.run_all --stage evaluate --allow-test --purpose "复现"
```

评估阶段读取测试集一次，结果写入 `output/runs/`。如需从原始文件重建切分，先运行：

```bash
PYTHONPATH=. .venv/bin/python -m src.clean
```

辅助分析（似然比检验、Lasso 选中频率）在 refit 产生 `artifacts/` 后运行：

```bash
PYTHONPATH=. .venv/bin/python reports/lr_tests_B.py artifacts
PYTHONPATH=. .venv/bin/python -m src.models.pca_shrink --stability --configs main keep_dup keep_other
```

## 说明

本仓库只收录复现所需的代码、配置与数据，不含其他工作文件。
