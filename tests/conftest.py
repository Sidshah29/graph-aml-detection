from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amlgraph.config import SimulatorConfig
from amlgraph.data.schema import TransactionData, coerce_transactions, derive_account_labels
from amlgraph.data.simulator import simulate


@pytest.fixture(scope="session")
def small_world() -> TransactionData:
    cfg = SimulatorConfig(n_accounts=800, n_banks=8, n_days=20, n_schemes=25)
    return simulate(cfg, seed=11)


def make_data(edges: list[tuple[int, int, float]], n: int, laundering: set[int] | None = None) -> TransactionData:
    """Build a tiny hand-specified dataset: edges are (src, dst, usd); laundering = edge indices."""
    laundering = laundering or set()
    start = pd.Timestamp("2022-09-01")
    tx = pd.DataFrame(
        {
            "timestamp": [start + pd.Timedelta(hours=i) for i in range(len(edges))],
            "src": [e[0] for e in edges],
            "dst": [e[1] for e in edges],
            "amount_paid": [e[2] for e in edges],
            "currency_paid": "US Dollar",
            "amount_received": [e[2] for e in edges],
            "currency_received": "US Dollar",
            "amount_usd": [e[2] for e in edges],
            "payment_format": "ACH",
            "is_laundering": [int(i in laundering) for i in range(len(edges))],
            "typology": ["cycle" if i in laundering else "" for i in range(len(edges))],
        }
    )
    tx = coerce_transactions(tx)
    accounts = pd.DataFrame(
        {
            "account": np.arange(n),
            "account_id": [f"0:{i}" for i in range(n)],
            "bank": np.zeros(n, dtype=np.int64),
            "label": derive_account_labels(tx, n),
        }
    )
    return TransactionData(tx, accounts).validate()
