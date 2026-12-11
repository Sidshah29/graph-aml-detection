"""A conventional threshold-based transaction-monitoring rule engine.

This is the incumbent most banks still run: a library of hand-written scenarios, each a threshold
on an account aggregate, with an alert raised when any scenario fires. It is included so the
benchmark covers all three generations of AML detection (rules -> tabular ML -> graph ML).

The score of an account is the weighted number of scenarios it triggers, so the engine still
produces a ranking (with heavy ties, which is exactly how such systems behave in practice).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from amlgraph.config import RulesConfig


@dataclass(frozen=True)
class Rule:
    name: str
    description: str
    weight: float
    fn: Callable[[pd.DataFrame, RulesConfig], pd.Series]


RULES: list[Rule] = [
    Rule(
        "structuring",
        "3+ transactions within 10% below the reporting threshold (either direction)",
        2.0,
        lambda f, c: (f["out_n_near_threshold"] >= c.structuring_min_count)
        | (f["in_n_near_threshold"] >= c.structuring_min_count),
    ),
    Rule(
        "large_cash",
        "any cash transaction at or above the large-cash threshold",
        1.5,
        lambda f, c: f["max_cash_usd"] >= c.large_cash_usd,
    ),
    Rule(
        "rapid_movement",
        "most incoming value forwarded within the pass-through window (and material volume)",
        1.5,
        lambda f, c: (f["pass_through_ratio"] >= c.rapid_movement_ratio) & (f["in_usd_sum"] >= 5_000),
    ),
    Rule(
        "high_fan_out",
        "pays an unusually large number of distinct counterparties",
        1.0,
        lambda f, c: f["out_unique_cp"] >= c.high_fan_out,
    ),
    Rule(
        "high_fan_in",
        "receives from an unusually large number of distinct counterparties",
        1.0,
        lambda f, c: f["in_unique_cp"] >= c.high_fan_in,
    ),
    Rule(
        "crypto_heavy",
        "majority of outgoing value moved through crypto rails",
        1.0,
        lambda f, c: (f["out_share_bitcoin"] >= 0.5) & (f["out_usd_sum"] >= 5_000),
    ),
    Rule(
        "velocity_spike",
        "10+ transactions on a single day",
        0.5,
        lambda f, c: f["max_tx_per_day"] >= 10,
    ),
]


class RuleEngine:
    def __init__(self, cfg: RulesConfig | None = None, rules: list[Rule] | None = None) -> None:
        self.cfg = cfg or RulesConfig()
        self.rules = rules or RULES

    @staticmethod
    def prepare(features: pd.DataFrame, tx: pd.DataFrame) -> pd.DataFrame:
        cash = tx.loc[tx["payment_format"].astype(str) == "Cash"]
        max_cash = pd.concat(
            [cash.groupby("src")["amount_usd"].max(), cash.groupby("dst")["amount_usd"].max()], axis=1
        ).max(axis=1)
        return features.assign(max_cash_usd=max_cash.reindex(features.index).fillna(0.0))

    def fired(self, prepared: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({r.name: r.fn(prepared, self.cfg).astype(bool) for r in self.rules}, index=prepared.index)

    def score(self, prepared: pd.DataFrame) -> np.ndarray:
        fired = self.fired(prepared)
        weights = np.array([r.weight for r in self.rules])
        return fired.to_numpy(dtype=float) @ weights
