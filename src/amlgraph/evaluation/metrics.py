"""Operating-point metrics for alert generation under analyst-capacity constraints.

ROC-AUC is reported for completeness but is not the headline: with a ~1-5% positive rate it is
dominated by the easy negatives. The quantities that matter operationally are

* **recall at a fixed false-positive rate** - "if compliance can tolerate alerting on 1% of clean
  accounts, how much laundering do we catch?"
* **precision at k** - "of the top-k alerts an analyst team can review this cycle, how many are real?"
* **PR-AUC (average precision)** - threshold-free summary of the precision/recall trade-off.

All thresholds are strict (``score > threshold``) and chosen so the realised FPR never exceeds the
target, which keeps the comparison honest when models produce tied scores (rule engines do).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score


def threshold_at_fpr(y: np.ndarray, scores: np.ndarray, fpr: float) -> float:
    neg = np.sort(scores[y == 0])[::-1]
    allowed = int(np.floor(fpr * len(neg)))
    if allowed >= len(neg):
        return -np.inf
    return float(neg[allowed])


def recall_at_fpr(y: np.ndarray, scores: np.ndarray, fpr: float) -> tuple[float, float, float]:
    """Return (recall, precision, realised_fpr) at the largest threshold with FPR <= ``fpr``."""
    thr = threshold_at_fpr(y, scores, fpr)
    pred = scores > thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    recall = tp / max(int((y == 1).sum()), 1)
    precision = tp / max(tp + fp, 1)
    realised = fp / max(int((y == 0).sum()), 1)
    return recall, precision, realised


def precision_at_k(y: np.ndarray, scores: np.ndarray, k: int) -> float:
    k = min(k, len(y))
    order = np.argsort(-scores, kind="stable")[:k]
    return float(y[order].mean())


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thr = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    idx = int(np.nanargmax(f1[:-1])) if len(thr) else 0
    return float(thr[idx]) if len(thr) else 0.5


def evaluate_scores(
    y: np.ndarray,
    scores: np.ndarray,
    fpr_targets: list[float],
    ks: list[int],
    f1_threshold: float | None = None,
) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=float)
    out: dict[str, float] = {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)) if 0 < y.sum() < len(y) else float("nan"),
        "positive_rate": float(y.mean()),
    }
    for f in fpr_targets:
        r, p, _ = recall_at_fpr(y, scores, f)
        out[f"recall@fpr{f:g}"] = r
        out[f"precision@fpr{f:g}"] = p
    for k in ks:
        out[f"precision@{k}"] = precision_at_k(y, scores, k)
    if f1_threshold is not None:
        pred = scores >= f1_threshold
        out["f1"] = float(f1_score(y, pred, zero_division=0))
        out["f1_precision"] = float((y[pred] == 1).mean()) if pred.any() else 0.0
        out["f1_recall"] = float(pred[y == 1].mean()) if y.sum() else 0.0
    return out


def bootstrap_ci(
    y: np.ndarray,
    scores: np.ndarray,
    metric: str,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
    fpr: float = 0.01,
) -> tuple[float, float]:
    """Percentile bootstrap CI for ``pr_auc`` or ``recall_at_fpr`` on a fixed test set."""
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, sb = y[idx], scores[idx]
        if yb.sum() == 0:
            continue
        if metric == "pr_auc":
            vals.append(average_precision_score(yb, sb))
        elif metric == "recall_at_fpr":
            vals.append(recall_at_fpr(yb, sb, fpr)[0])
        else:
            raise ValueError(metric)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_bootstrap_delta(
    y: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap of PR-AUC(a) - PR-AUC(b) on the same resampled test nodes."""
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].sum() == 0:
            continue
        deltas.append(average_precision_score(y[idx], scores_a[idx]) - average_precision_score(y[idx], scores_b[idx]))
    d = np.asarray(deltas)
    return {
        "delta_mean": float(d.mean()),
        "ci_low": float(np.quantile(d, 0.025)),
        "ci_high": float(np.quantile(d, 0.975)),
        "p_value_one_sided": float((d <= 0).mean()),
    }
