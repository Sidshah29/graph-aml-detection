"""Adapter for the IBM "Transactions for Anti Money Laundering" (AMLworld) dataset.

Source: Altman et al., "Realistic Synthetic Financial Transactions for Anti-Money Laundering
Models", NeurIPS 2023 Datasets & Benchmarks. Distributed on Kaggle as
``ealtman2019/ibm-transactions-for-anti-money-laundering-aml``.

Raw schema (``*_Trans.csv``)::

    Timestamp, From Bank, Account, To Bank, Account, Amount Received, Receiving Currency,
    Amount Paid, Payment Currency, Payment Format, Is Laundering

The second ``Account`` column is de-duplicated by pandas to ``Account.1``. Accounts are only
unique within a bank, so the canonical ``account_id`` is ``"<bank>:<account>"``.

The optional ``*_Patterns.txt`` file lists every injected laundering attempt between
``BEGIN LAUNDERING ATTEMPT - <TYPE>`` / ``END LAUNDERING ATTEMPT`` markers; it is used only to
attach a typology name to laundering transactions for per-typology evaluation.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from amlgraph.data.schema import TransactionData, coerce_transactions, derive_account_labels, to_usd

logger = logging.getLogger(__name__)

KAGGLE_DATASET = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
RAW_COLUMNS = [
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account.1",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
]
TYPOLOGY_MAP = {
    "FAN-OUT": "fan_out",
    "FAN-IN": "fan_in",
    "CYCLE": "cycle",
    "SCATTER-GATHER": "scatter_gather",
    "GATHER-SCATTER": "gather_scatter",
    "BIPARTITE": "bipartite",
    "STACK": "stack",
    "RANDOM": "layering_chain",
}
_BEGIN = re.compile(r"BEGIN LAUNDERING ATTEMPT\s*-\s*([A-Z\-]+)")


def download(dest: str | Path, file: str = "HI-Small_Trans.csv") -> Path:
    """Download one file of the dataset with the Kaggle CLI (requires ``~/.kaggle/kaggle.json``)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if shutil.which("kaggle") is None:
        raise RuntimeError(
            "The kaggle CLI is not installed. `pip install kaggle`, put your API token in "
            f"~/.kaggle/kaggle.json, or download {file} manually from "
            f"https://www.kaggle.com/datasets/{KAGGLE_DATASET} into {dest}."
        )
    cmd = ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-f", file, "-p", str(dest), "--unzip"]
    logger.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    path = dest / file
    if not path.exists():
        raise FileNotFoundError(f"Download finished but {path} is missing")
    return path


def parse_patterns(path: str | Path) -> pd.DataFrame:
    """Parse ``*_Patterns.txt`` into one row per laundering transaction with its typology."""
    rows: list[list[str]] = []
    current: str | None = None
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            match = _BEGIN.match(line)
            if match:
                current = TYPOLOGY_MAP.get(match.group(1), match.group(1).lower())
                continue
            if line.startswith("END LAUNDERING ATTEMPT"):
                current = None
                continue
            if current is not None:
                parts = line.split(",")
                if len(parts) >= 11:
                    rows.append([*parts[:11], current])
    frame = pd.DataFrame(rows, columns=[*RAW_COLUMNS, "typology"])
    return frame


def _pattern_key(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["Timestamp"].astype(str).str.strip()
        + "|" + frame["From Bank"].astype(str).str.lstrip("0")
        + "|" + frame["Account"].astype(str)
        + "|" + frame["To Bank"].astype(str).str.lstrip("0")
        + "|" + frame["Account.1"].astype(str)
        + "|" + pd.to_numeric(frame["Amount Paid"]).round(2).astype(str)
    )


def load(
    path: str | Path,
    patterns_path: str | Path | None = None,
    max_rows: int | None = None,
) -> TransactionData:
    """Load an AMLworld ``*_Trans.csv`` file into the canonical schema."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See `amlgraph download-ibm --help`.")
    raw = pd.read_csv(
        path,
        nrows=max_rows,
        dtype={"From Bank": str, "To Bank": str, "Account": str, "Account.1": str},
    )
    if list(raw.columns) != RAW_COLUMNS:
        raise ValueError(f"Unexpected columns in {path}: {list(raw.columns)}")
    logger.info("Read %d raw transactions from %s", len(raw), path.name)

    src_id = raw["From Bank"].str.lstrip("0").replace("", "0") + ":" + raw["Account"]
    dst_id = raw["To Bank"].str.lstrip("0").replace("", "0") + ":" + raw["Account.1"]
    codes, uniques = pd.factorize(pd.concat([src_id, dst_id], ignore_index=True))
    n = len(raw)

    typology = np.full(n, "", dtype=object)
    if patterns_path is not None and Path(patterns_path).exists():
        patterns = parse_patterns(patterns_path)
        lookup = dict(zip(_pattern_key(patterns), patterns["typology"], strict=False))
        typology = _pattern_key(raw).map(lookup).fillna("").to_numpy(dtype=object)
        logger.info("Matched %d transactions to laundering patterns", int((typology != "").sum()))
    typology[(raw["Is Laundering"].to_numpy() == 1) & (typology == "")] = "unattributed"
    typology[raw["Is Laundering"].to_numpy() == 0] = ""

    tx = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(raw["Timestamp"], format="%Y/%m/%d %H:%M"),
            "src": codes[:n],
            "dst": codes[n:],
            "amount_paid": raw["Amount Paid"].astype(float),
            "currency_paid": raw["Payment Currency"],
            "amount_received": raw["Amount Received"].astype(float),
            "currency_received": raw["Receiving Currency"],
            "amount_usd": to_usd(raw["Amount Paid"], raw["Payment Currency"]),
            "payment_format": raw["Payment Format"],
            "is_laundering": raw["Is Laundering"].astype(np.int8),
            "typology": typology,
        }
    )
    tx = coerce_transactions(tx)
    banks = pd.Series(uniques).str.split(":").str[0].astype(np.int64)
    accounts = pd.DataFrame(
        {
            "account": np.arange(len(uniques), dtype=np.int64),
            "account_id": uniques.astype(str),
            "bank": banks.to_numpy(),
            "label": derive_account_labels(tx, len(uniques)),
        }
    )
    return TransactionData(tx, accounts).validate()
