from __future__ import annotations

import numpy as np
import pytest

from amlgraph.config import SplitConfig
from amlgraph.evaluation.metrics import (
    evaluate_scores,
    paired_bootstrap_delta,
    precision_at_k,
    recall_at_fpr,
)
from amlgraph.evaluation.splits import make_split


def test_recall_at_fpr_never_exceeds_budget():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.05).astype(int)
    s = rng.random(5000) + y * 0.5
    for f in (0.01, 0.05, 0.1):
        r, p, realised = recall_at_fpr(y, s, f)
        assert realised <= f + 1e-12
        assert 0 <= r <= 1 and 0 <= p <= 1


def test_recall_at_fpr_with_ties_is_conservative():
    # A rule engine with tied scores: alerting on every '1' would exceed 1% FPR -> recall is 0.
    y = np.array([1] * 10 + [0] * 990)
    s = np.array([1.0] * 10 + [1.0] * 100 + [0.0] * 890)
    r, _, realised = recall_at_fpr(y, s, 0.01)
    assert r == 0.0 and realised == 0.0


def test_perfect_classifier():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    m = evaluate_scores(y, s, [0.01], [2], f1_threshold=0.5)
    assert m["pr_auc"] == pytest.approx(1.0)
    assert m["recall@fpr0.01"] == 1.0
    assert m["precision@2"] == 1.0
    assert m["f1"] == 1.0


def test_precision_at_k():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1])
    assert precision_at_k(y, s, 1) == 1.0
    assert precision_at_k(y, s, 2) == 0.5


def test_paired_bootstrap_detects_better_model():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.1).astype(int)
    good = y + rng.normal(0, 0.5, 2000)
    bad = y + rng.normal(0, 2.0, 2000)
    res = paired_bootstrap_delta(y, good, bad, n_boot=200)
    assert res["delta_mean"] > 0 and res["ci_low"] > 0 and res["p_value_one_sided"] < 0.05


@pytest.mark.parametrize("strategy", ["stratified", "temporal"])
def test_split_partitions_active_nodes(strategy):
    rng = np.random.default_rng(2)
    labels = (rng.random(1000) < 0.08).astype(int)
    active = rng.random(1000) < 0.95
    split = make_split(labels, active, SplitConfig(strategy=strategy), seed=0, first_seen=rng.random(1000))
    allidx = np.concatenate([split.train, split.val, split.test])
    assert len(allidx) == len(set(allidx)) == active.sum()
    assert set(allidx) == set(np.flatnonzero(active))
    if strategy == "stratified":
        assert abs(labels[split.test].mean() - labels[active].mean()) < 0.02
