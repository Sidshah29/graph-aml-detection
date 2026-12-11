"""Data sources. Everything is converted to the canonical schema in :mod:`amlgraph.data.schema`."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from amlgraph.config import DataConfig
from amlgraph.data.schema import TransactionData

logger = logging.getLogger(__name__)


def load_dataset(cfg: DataConfig, seed: int = 0) -> TransactionData:
    """Dispatch on ``cfg.source`` and return validated canonical data."""
    if cfg.source == "simulator":
        from amlgraph.data.simulator import simulate

        return simulate(cfg.simulator, seed=seed)
    if cfg.source == "ibm":
        from amlgraph.data import ibm

        if not cfg.ibm_path:
            raise ValueError("data.ibm_path must be set when data.source == 'ibm'")
        return ibm.load(cfg.ibm_path, cfg.ibm_patterns_path, cfg.ibm_max_rows)
    raise ValueError(f"Unknown data source {cfg.source!r}")


def save_dataset(data: TransactionData, directory: str | Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data.transactions.to_parquet(directory / "transactions.parquet", index=False)
    data.accounts.to_parquet(directory / "accounts.parquet", index=False)


def read_dataset(directory: str | Path) -> TransactionData:
    directory = Path(directory)
    return TransactionData(
        pd.read_parquet(directory / "transactions.parquet"),
        pd.read_parquet(directory / "accounts.parquet"),
    ).validate()
