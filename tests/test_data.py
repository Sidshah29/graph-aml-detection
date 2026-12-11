from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amlgraph.config import SimulatorConfig
from amlgraph.data import ibm, read_dataset, save_dataset
from amlgraph.data.schema import SchemaError, to_usd
from amlgraph.data.simulator import simulate

TYPOLOGIES = {"fan_out", "fan_in", "cycle", "scatter_gather", "gather_scatter", "bipartite", "stack", "layering_chain"}


def test_simulator_is_deterministic():
    cfg = SimulatorConfig(n_accounts=300, n_banks=5, n_days=10, n_schemes=8)
    a, b = simulate(cfg, seed=5), simulate(cfg, seed=5)
    pd.testing.assert_frame_equal(a.transactions, b.transactions)
    c = simulate(cfg, seed=6)
    assert not a.transactions["amount_usd"].equals(c.transactions["amount_usd"])


def test_simulator_schema_and_labels(small_world):
    tx, acc = small_world.transactions, small_world.accounts
    assert tx["timestamp"].is_monotonic_increasing
    assert set(tx.loc[tx.is_laundering == 1, "typology"].astype(str)) <= TYPOLOGIES
    assert (tx.loc[tx.is_laundering == 0, "typology"].astype(str) == "").all()
    # Account labels are exactly the endpoints of laundering transactions.
    bad = set(tx.loc[tx.is_laundering == 1, "src"]) | set(tx.loc[tx.is_laundering == 1, "dst"])
    assert set(np.flatnonzero(acc["label"].to_numpy())) == bad
    assert 0 < acc["label"].mean() < 0.5


def test_simulator_usd_consistency(small_world):
    tx = small_world.transactions
    recomputed = to_usd(tx["amount_paid"], tx["currency_paid"])
    np.testing.assert_allclose(recomputed, tx["amount_usd"], rtol=2e-3, atol=0.02)


def test_cycle_typology_closes(small_world):
    tx = small_world.transactions
    cyc = tx[tx["typology"].astype(str) == "cycle"]
    if cyc.empty:
        pytest.skip("no cycle scheme drawn")
    # Every account in a cycle scheme both sends and receives laundering funds.
    assert set(cyc["src"]) == set(cyc["dst"])


def test_structuring_amounts_below_threshold():
    cfg = SimulatorConfig(n_accounts=400, n_banks=5, n_days=15, n_schemes=30, structuring_prob=1.0,
                          typology_weights={"fan_out": 1.0})
    tx = simulate(cfg, seed=1).transactions
    bad = tx.loc[tx.is_laundering == 1, "amount_usd"]
    assert (bad < cfg.reporting_threshold_usd).all() and (bad >= 0.8 * cfg.reporting_threshold_usd - 0.01).all()


def test_roundtrip_parquet(tmp_path, small_world):
    save_dataset(small_world, tmp_path)
    back = read_dataset(tmp_path)
    assert back.n_transactions == small_world.n_transactions
    assert back.summary() == small_world.summary()


def test_unknown_currency_raises():
    with pytest.raises(SchemaError):
        to_usd(np.array([1.0]), np.array(["Doubloon"]))


IBM_CSV = """Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering
2022/09/01 00:20,010,8000EBD30,010,8000EBD30,3697.34,US Dollar,3697.34,US Dollar,Reinvestment,0
2022/09/01 00:20,03208,8000F4580,001,8000F5340,0.01,US Dollar,0.01,US Dollar,Cheque,0
2022/09/01 00:06,021174,800737690,012,80011F990,2848.96,Euro,2848.96,Euro,ACH,1
2022/09/02 10:00,012,80011F990,03208,8000F4580,2800.00,Euro,2800.00,Euro,Wire,1
"""

IBM_PATTERNS = """BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 16-degree Fan-Out
2022/09/01 00:06,021174,800737690,012,80011F990,2848.96,Euro,2848.96,Euro,ACH,1
END LAUNDERING ATTEMPT - FAN-OUT
"""


def test_ibm_adapter(tmp_path):
    trans = tmp_path / "HI-Small_Trans.csv"
    pats = tmp_path / "HI-Small_Patterns.txt"
    trans.write_text(IBM_CSV)
    pats.write_text(IBM_PATTERNS)
    data = ibm.load(trans, pats)
    tx, acc = data.transactions, data.accounts
    assert len(tx) == 4 and len(acc) == 5
    assert set(acc["account_id"]) >= {"10:8000EBD30", "21174:800737690", "12:80011F990"}
    typ = dict(zip(tx["amount_paid"], tx["typology"].astype(str), strict=True))
    assert typ[2848.96] == "fan_out"
    assert typ[2800.0] == "unattributed"  # laundering but not listed in the patterns file
    assert acc.loc[acc.account_id == "3208:8000F4580", "label"].item() == 1
    assert tx["amount_usd"].iloc[0] == pytest.approx(2848.96 * 1.08)
