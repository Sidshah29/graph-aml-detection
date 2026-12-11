from __future__ import annotations

import numpy as np
import pytest

from amlgraph.features import tabular_features
from amlgraph.models.rules import RuleEngine
from tests.conftest import make_data


def test_tabular_basic_aggregates():
    data = make_data([(0, 1, 9_500), (0, 2, 9_600), (0, 3, 9_700), (1, 0, 50)], n=5)
    f = tabular_features(data.transactions, data.accounts)
    assert f.loc[0, "out_n"] == 3 and f.loc[0, "in_n"] == 1
    assert f.loc[0, "out_unique_cp"] == 3
    assert f.loc[0, "out_n_near_threshold"] == 3
    assert f.loc[0, "out_usd_sum"] == pytest.approx(28_800)
    assert (f.loc[4] == 0).all()  # inactive account is all zeros, not NaN
    assert not f.isna().any().any()


def test_pass_through_ratio():
    # account 1 receives 1000 and forwards 900 one hour later -> ratio 0.9
    data = make_data([(0, 1, 1000), (1, 2, 900)], n=3)
    f = tabular_features(data.transactions, data.accounts)
    assert f.loc[1, "pass_through_ratio"] == pytest.approx(0.9)
    assert f.loc[0, "pass_through_ratio"] == 0


def test_rule_engine_structuring_fires():
    data = make_data([(0, 1, 9_500), (0, 2, 9_600), (0, 3, 9_700), (4, 1, 20)], n=5)
    f = tabular_features(data.transactions, data.accounts)
    prepared = RuleEngine.prepare(f, data.transactions)
    fired = RuleEngine().fired(prepared)
    assert fired.loc[0, "structuring"] and not fired.loc[4, "structuring"]
    scores = RuleEngine().score(prepared)
    assert scores[0] == scores.max() and np.isfinite(scores).all()
