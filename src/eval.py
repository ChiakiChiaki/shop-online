# -*- coding: utf-8 -*-
"""统一评估（D 实现）。

指标：log loss 为主，AUC / AP 为辅；禁止用准确率选模型。
区间：配对 Bootstrap，按 group_id 成组抽样；仅主分析的八项主要比较用
Bonferroni 调整，辅助比较与两项数据敏感性只报 95% 区间（手册 4.3、8）。

约定
----
- 预测固定为 ``id,p`` 表；进入任何指标计算前，必须先经 ``validate_predictions``
  按数据的 id 顺序对齐成一维数组。指标函数拒绝 pandas 对象，避免索引被静默丢弃。
- Δ = LogLoss(参照) − LogLoss(新模型)，Δ > 0 表示新模型更好。
- 本模块不读取数据文件，也不区分 val / test。
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    from . import config
except ImportError:  # 直接运行 src/ 下脚本时
    import config


# ---------------------------------------------------------------------------
# 预测校验（手册 6.1.1、6.2）
# ---------------------------------------------------------------------------

class PredictionError(ValueError):
    """预测不满足 id,p 契约。任何解析、类型、对齐问题都归为此类。"""


_INT_RE = re.compile(r"-?[0-9]+")
_INT64_MIN, _INT64_MAX = np.iinfo(np.int64).min, np.iinfo(np.int64).max


def _int_ids(values, name: str, side: str) -> np.ndarray:
    """id 必须是整数类型（不接受布尔、浮点、字符串），且无缺失。"""
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise PredictionError(f"{name}: {side} id 必须是一维")
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.integer):
        raise PredictionError(f"{name}: {side} id 必须为整数类型，实际 {arr.dtype}")
    return arr.astype(np.int64)


def validate_predictions(pred: pd.DataFrame, expected_ids, name: str = "pred") -> np.ndarray:
    """严格校验预测并按 expected_ids 的顺序返回一维概率数组。

    检查：列恰为 id,p；两侧 id 为整数且无缺失、无重复；p 为数值、有限、在 [0,1]；
    id 集合与 expected_ids 完全一致（不多、不少）。任何异常都转为 PredictionError。
    """
    try:
        if not isinstance(pred, pd.DataFrame):
            raise PredictionError(f"{name}: 预测必须是 DataFrame")
        if list(pred.columns) != ["id", "p"]:
            raise PredictionError(f"{name}: 列必须恰为 ['id', 'p']，实际 {list(pred.columns)}")
        # 只按显式 id 列对齐，忽略 pandas 索引（CSV 字段数已在 read_prediction_csv 逐行核对）
        pred = pred.reset_index(drop=True)
        if pred["id"].isna().any() or pred["p"].isna().any():
            raise PredictionError(f"{name}: id 或 p 存在缺失")
        ids = _int_ids(pred["id"].to_numpy(), name, "预测")
        expected = pd.Index(_int_ids(np.asarray(expected_ids), name, "参照"))
        if expected.has_duplicates:
            raise PredictionError(f"{name}: 参照 id 本身重复，检查数据文件")
        got = pd.Index(ids)
        if got.has_duplicates:
            raise PredictionError(f"{name}: id 重复，例如 {got[got.duplicated()].unique()[:5].tolist()}")
        if pred["p"].dtype == bool or not np.issubdtype(pred["p"].dtype, np.number):
            raise PredictionError(f"{name}: p 必须为数值类型，实际 {pred['p'].dtype}")
        p = pred["p"].to_numpy(dtype=float)
        if not np.all(np.isfinite(p)):
            raise PredictionError(f"{name}: p 含非有限值")
        if np.any((p < 0) | (p > 1)):
            raise PredictionError(f"{name}: p 超出 [0,1]")
        missing, extra = expected.difference(got), got.difference(expected)
        if len(missing) or len(extra):
            raise PredictionError(
                f"{name}: id 与数据不一致，缺 {len(missing)} 行，多 {len(extra)} 行"
                f"（缺例 {missing[:5].tolist()}，多例 {extra[:5].tolist()}）")
        return pd.Series(p, index=got).reindex(expected).to_numpy()
    except PredictionError:
        raise
    except Exception as e:  # 类型转换等意外错误也登记为该模型失败
        raise PredictionError(f"{name}: {type(e).__name__}: {e}") from e


def read_prediction_csv(path, name: str | None = None) -> pd.DataFrame:
    """读取 id,p 文件：先按 csv 逐行核对字段数，再严格转换类型。

    不使用 pandas 自动推断，避免“数据行比表头多一列时首列被当成索引”。
    id 只接受十进制整数字符串；p 只接受可解析为浮点的字符串。
    """
    name = name or str(path)
    try:
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        if not rows or rows[0] != ["id", "p"]:
            raise PredictionError(f"{name}: 表头必须恰为 id,p，实际 {rows[0] if rows else '空文件'}")
        ids, ps = [], []
        for lineno, row in enumerate(rows[1:], start=2):
            if len(row) != 2:
                raise PredictionError(f"{name}: 第 {lineno} 行有 {len(row)} 个字段，应为 2")
            sid, sp = row[0].strip(), row[1].strip()
            if not _INT_RE.fullmatch(sid):
                raise PredictionError(f"{name}: 第 {lineno} 行 id={sid!r} 不是十进制整数")
            iv = int(sid)
            if not _INT64_MIN <= iv <= _INT64_MAX:
                raise PredictionError(f"{name}: 第 {lineno} 行 id={sid!r} 超出 int64 范围")
            try:
                pv = float(sp)
            except ValueError:
                raise PredictionError(f"{name}: 第 {lineno} 行 p={sp!r} 不是数值") from None
            ids.append(iv)
            ps.append(pv)
        return pd.DataFrame({"id": np.array(ids, dtype=np.int64), "p": np.array(ps, dtype=float)})
    except PredictionError:
        raise
    except Exception as e:  # 读取、解码、解析中的任何意外都只算该模型失败
        raise PredictionError(f"{name}: {type(e).__name__}: {e}") from e


def load_predictions(path, expected_ids, name: str | None = None) -> np.ndarray:
    """读取并校验 id,p 文件，返回按 expected_ids 对齐的一维概率。"""
    name = name or str(path)
    return validate_predictions(read_prediction_csv(path, name), expected_ids, name=name)


def consistency_check(ids, p_ref, p_new, tol: float | None = None) -> dict:
    """逐 id 预测一致性（手册 3.3：pca_k6 对 base，最大绝对差 ≤ 1e-5）。"""
    tol = config.CONSISTENCY_TOL if tol is None else tol
    a, b = _as_prob(p_ref, "p_ref"), _as_prob(p_new, "p_new", len(_as_prob(p_ref, "p_ref")))
    ids = np.asarray(ids)
    diff = np.abs(a - b)
    k = int(np.argmax(diff))
    return {"max_abs_diff": float(diff[k]), "at_id": int(ids[k]), "tolerance": tol,
            "passed": bool(diff[k] <= tol)}


# ---------------------------------------------------------------------------
# 点指标
# ---------------------------------------------------------------------------

def _as_1d(x, name: str, n: int | None = None) -> np.ndarray:
    if isinstance(x, (pd.Series, pd.DataFrame)):
        raise TypeError(f"{name}: 不接受 pandas 对象；请先用 validate_predictions 按 id 对齐，"
                        "或显式 .to_numpy()")
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise ValueError(f"{name}: 必须是一维数组，实际形状 {arr.shape}")
    if n is not None and arr.size != n:
        raise ValueError(f"{name}: 长度 {arr.size} 与标签长度 {n} 不一致")
    return arr


def _as_binary(y_true) -> np.ndarray:
    y = _as_1d(y_true, "y_true")
    if y.dtype == bool:
        return y.astype(float)
    if not np.issubdtype(y.dtype, np.number):
        raise ValueError(f"y_true 必须为布尔或 0/1 数值，实际 {y.dtype}")
    y = y.astype(float)
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError("y_true 只能是 0/1 或布尔")
    return y


def _as_prob(p, name: str = "p", n: int | None = None) -> np.ndarray:
    arr = _as_1d(p, name, n).astype(float)
    if not np.all(np.isfinite(arr)) or np.any((arr < 0) | (arr > 1)):
        raise ValueError(f"{name}: 概率须有限且在 [0,1]")
    return arr


def row_log_loss(y_true, p) -> np.ndarray:
    """逐行 log loss，概率截断到 [PROB_CLIP, 1 − PROB_CLIP]。"""
    y = _as_binary(y_true)
    p = np.clip(_as_prob(p, n=y.size), config.PROB_CLIP, 1 - config.PROB_CLIP)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def log_loss(y_true, p) -> float:
    """平均 log loss；y_true 为 0/1，p 为购买概率（一维、已对齐）。"""
    return float(row_log_loss(y_true, p).mean())


def roc_auc(y_true, p) -> float:
    """AUC；单一标签时不可计算，返回 nan（不填 0）。"""
    y = _as_binary(y_true)
    p = _as_prob(p, n=y.size)
    return float("nan") if np.unique(y).size < 2 else float(roc_auc_score(y, p))


def average_precision(y_true, p) -> float:
    """AP；单一标签时不可计算，返回 nan。"""
    y = _as_binary(y_true)
    p = _as_prob(p, n=y.size)
    return float("nan") if np.unique(y).size < 2 else float(average_precision_score(y, p))


def model_role(model: str) -> str:
    if model in config.MODELS:
        return "主模型"
    if model in config.AUX_MODELS:
        return "辅助/检查"
    return "其他"


def score_table(y_true, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    """各模型的 n、购买率、log loss、AUC、AP；九类主模型在前。不含准确率。"""
    y = _as_binary(y_true)
    order = {m: i for i, m in enumerate(config.MODELS + config.AUX_MODELS)}
    rows = []
    for model in sorted(preds, key=lambda m: order.get(m, len(order))):
        p = preds[model]
        rows.append({"model": model, "role": model_role(model), "n": int(y.size),
                     "purchase_rate": float(y.mean()), "log_loss": log_loss(y, p),
                     "auc": roc_auc(y, p), "ap": average_precision(y, p)})
    return pd.DataFrame(rows, columns=["model", "role", "n", "purchase_rate",
                                       "log_loss", "auc", "ap"])


# ---------------------------------------------------------------------------
# 配对 Bootstrap（手册 4.4）
# ---------------------------------------------------------------------------

def _group_codes(groups, n: int) -> tuple[np.ndarray, int]:
    if groups is None:
        return np.arange(n), n
    # group_id 只用于分组，不涉及与预测的对齐，允许 Series 直接传入
    if isinstance(groups, (pd.Series, pd.Index)):
        groups = groups.to_numpy()
    g = _as_1d(groups, "groups", n)
    if pd.isna(g).any():
        raise ValueError("groups 含缺失值：每行都必须有 group_id")
    codes, uniques = pd.factorize(g)
    return codes, len(uniques)


def bootstrap_weight_chunks(groups, n_rows: int, n_boot: int, seed: int, chunk: int = 1000):
    """按组有放回抽样，逐块产出行权重矩阵 (chunk, n_rows)。

    从 G 个组中有放回抽 G 次，等价于各组抽中次数服从 Multinomial(G, 1/G)。
    抽中一组时组内全部行一起进入，组被抽中 k 次则组内每行权重为 k；
    之后按“抽中的全部行”求平均损失（权重和为分母），不是各组等权平均。
    同一 seed 产出完全相同的序列，供所有比较共用。
    """
    codes, n_groups = _group_codes(groups, n_rows)
    rng = np.random.default_rng(seed)
    probs = np.full(n_groups, 1.0 / n_groups)
    done = 0
    while done < n_boot:
        m = min(chunk, n_boot - done)
        counts = rng.multinomial(n_groups, probs, size=m)  # (m, G)
        yield counts[:, codes].astype(np.float64)          # (m, n_rows)
        done += m


def bootstrap_deltas(y_true, preds: dict[str, np.ndarray], comparisons, groups=None,
                     n_boot: int | None = None, seed: int | None = None) -> dict:
    """一次抽样序列同时计算多项比较的 Δ 分布；缺预测的比较跳过。"""
    n_boot = config.BOOT_N if n_boot is None else n_boot
    seed = config.BOOT_SEED if seed is None else seed
    y = _as_binary(y_true)
    losses = {m: row_log_loss(y, p) for m, p in preds.items()}
    usable = [(a, b) for a, b in comparisons if a in losses and b in losses]
    diffs = {c: losses[c[0]] - losses[c[1]] for c in usable}
    out = {c: [] for c in usable}
    if not usable:
        _group_codes(groups, y.size)  # 仍校验分组
        return {}
    for w in bootstrap_weight_chunks(groups, y.size, n_boot, seed):
        denom = w.sum(axis=1)
        for c, d in diffs.items():
            out[c].append(w @ d / denom)
    return {c: np.concatenate(v) for c, v in out.items()}


def judge_direction(lo: float, hi: float, delta: float) -> str:
    """手册 4.2 的方向/边际判读；等号不满足严格边界。"""
    if lo > delta:
        return "实质改善（L>δ）"
    if lo > 0:
        return "改善方向，未确认超过边际"
    if hi < -delta:
        return "实质退步（U<−δ）"
    if hi < 0:
        return "退步方向，未确认超过边际"
    return "方向证据不足"


def judge_noninferior(lo: float, delta: float) -> str:
    """手册 4.2 PCA 非劣：L > −δ。"""
    return "非劣成立" if lo > -delta else "不能排除超过边际的损失"


@dataclass
class ComparisonResult:
    ref: str
    new: str
    status: str
    basis: str = ""
    delta_point: float = float("nan")
    ci95: tuple = (float("nan"), float("nan"))
    ci_adjusted: tuple | None = None
    judgements: dict = field(default_factory=dict)


def compare_models(y_true, preds: dict[str, np.ndarray], comparisons, groups=None,
                   adjust: bool = True, n_boot: int | None = None, seed: int | None = None,
                   n_family: int | None = None, basis_label: str | None = None
                   ) -> list[ComparisonResult]:
    """对一组比较给出 Δ 点估计、95% 区间、（可选）Bonferroni 区间与判读。

    adjust=True：判读基于 Bonferroni 区间，分母 n_family（默认 len(comparisons)），
    缺预测的比较记 failed 但仍计入分母（手册 4.3）。
    adjust=False：只给 95% 区间，判读基于 95% 区间并标为探索性。
    """
    y = _as_binary(y_true)
    n_family = len(comparisons) if n_family is None else n_family
    alpha_adj = 0.05 / n_family
    basis = basis_label or (f"Bonferroni（{n_family} 项）" if adjust else "95%（探索性）")
    boot = bootstrap_deltas(y, preds, comparisons, groups, n_boot, seed)

    results = []
    for ref, new in comparisons:
        if (ref, new) not in boot:
            missing = [m for m in (ref, new) if m not in preds]
            results.append(ComparisonResult(ref, new, f"failed: 缺预测 {missing}", basis))
            continue
        draws = boot[(ref, new)]
        point = log_loss(y, preds[ref]) - log_loss(y, preds[new])
        ci95 = tuple(float(v) for v in np.quantile(draws, [0.025, 0.975]))
        ci_adj = (tuple(float(v) for v in np.quantile(draws, [alpha_adj / 2, 1 - alpha_adj / 2]))
                  if adjust else None)
        lo, hi = ci_adj if adjust else ci95
        judgements = {f"δ={d}": judge_direction(lo, hi, d) for d in config.MARGINS}
        if new in config.NONINFERIORITY_MODELS:
            judgements.update({f"非劣 δ={d}": judge_noninferior(lo, d) for d in config.MARGINS})
        results.append(ComparisonResult(ref, new, "ok", basis, point, ci95, ci_adj, judgements))
    return results


def comparisons_to_frame(results: list[ComparisonResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        row = {"reference": r.ref, "new": r.new, "status": r.status, "判读依据": r.basis,
               "delta": r.delta_point, "ci95_low": r.ci95[0], "ci95_high": r.ci95[1]}
        if r.ci_adjusted is not None:
            row["ci_adj_low"], row["ci_adj_high"] = r.ci_adjusted
        row.update(r.judgements)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_bootstrap(y_true, pred_a, pred_b, groups, n_boot=None, seed=None, n_family=None):
    """单项比较的便捷接口：pred_a 为参照，pred_b 为新模型（均为已对齐的一维数组）。

    返回 delta_point、ci95、ci_adjusted（Bonferroni，默认分母为八项主要比较）。
    """
    n_family = len(config.PRIMARY_COMPARISONS) if n_family is None else n_family
    (r,) = compare_models(y_true, {"a": pred_a, "b": pred_b}, [("a", "b")], groups,
                          adjust=True, n_boot=n_boot, seed=seed, n_family=n_family)
    return {"delta_point": r.delta_point, "ci95": r.ci95, "ci_adjusted": r.ci_adjusted,
            "judgements": r.judgements}
