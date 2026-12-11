"""Canonical transaction schema shared by every data source.

All downstream code (graph construction, features, models) consumes exactly this schema, so the
IBM AMLworld adapter and the simulator are interchangeable.

transactions
    tx_id            int64     row identifier
    timestamp        datetime64[ns]
    src, dst         int64     dense account indices in ``[0, n_accounts)``
    amount_paid      float64   in ``currency_paid``
    currency_paid    category
    amount_received  float64   in ``currency_received``
    currency_received category
    amount_usd       float64   normalised amount used for every cross-account comparison
    payment_format   category
    is_laundering    int8      transaction-level ground truth
    typology         category  laundering pattern name ("" for legitimate); never used as a feature

accounts
    account          int64     dense index
    account_id       str       source identifier (e.g. "<bank>:<hex account>")
    bank             int64
    label            int8      1 if the account sent or received any laundering transaction
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TX_COLUMNS: dict[str, str] = {
    "tx_id": "int64",
    "timestamp": "datetime64[ns]",
    "src": "int64",
    "dst": "int64",
    "amount_paid": "float64",
    "currency_paid": "category",
    "amount_received": "float64",
    "currency_received": "category",
    "amount_usd": "float64",
    "payment_format": "category",
    "is_laundering": "int8",
    "typology": "category",
}

ACCOUNT_COLUMNS: dict[str, str] = {
    "account": "int64",
    "account_id": "object",
    "bank": "int64",
    "label": "int8",
}

# Approximate USD value of one unit of each currency. Used only to put amounts on a common scale;
# the IBM dataset uses the same set of currencies.
USD_RATES: dict[str, float] = {
    "US Dollar": 1.0,
    "Euro": 1.08,
    "UK Pound": 1.27,
    "Swiss Franc": 1.12,
    "Canadian Dollar": 0.74,
    "Australian Dollar": 0.66,
    "Yen": 0.0068,
    "Yuan": 0.14,
    "Rupee": 0.012,
    "Mexican Peso": 0.058,
    "Brazil Real": 0.20,
    "Ruble": 0.011,
    "Saudi Riyal": 0.27,
    "Shekel": 0.27,
    "Bitcoin": 30_000.0,
}

PAYMENT_FORMATS: tuple[str, ...] = (
    "ACH",
    "Cheque",
    "Credit Card",
    "Wire",
    "Cash",
    "Reinvestment",
    "Bitcoin",
)


class SchemaError(ValueError):
    """Raised when a dataset does not satisfy the canonical schema."""


@dataclass
class TransactionData:
    """A validated pair of transactions / accounts frames."""

    transactions: pd.DataFrame
    accounts: pd.DataFrame

    @property
    def n_accounts(self) -> int:
        return len(self.accounts)

    @property
    def n_transactions(self) -> int:
        return len(self.transactions)

    def summary(self) -> dict[str, float]:
        tx, acc = self.transactions, self.accounts
        span = tx["timestamp"].max() - tx["timestamp"].min()
        return {
            "n_transactions": int(len(tx)),
            "n_accounts": int(len(acc)),
            "n_banks": int(acc["bank"].nunique()),
            "laundering_tx_rate": float(tx["is_laundering"].mean()),
            "laundering_account_rate": float(acc["label"].mean()),
            "n_laundering_tx": int(tx["is_laundering"].sum()),
            "n_laundering_accounts": int(acc["label"].sum()),
            "span_days": float(span / pd.Timedelta(days=1)),
            "total_volume_usd": float(tx["amount_usd"].sum()),
        }

    def validate(self) -> TransactionData:
        validate_transactions(self.transactions, n_accounts=len(self.accounts))
        validate_accounts(self.accounts)
        return self


def coerce_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Cast columns to canonical dtypes and order them; missing optional columns are filled."""
    df = df.copy()
    if "typology" not in df:
        df["typology"] = ""
    if "tx_id" not in df:
        df["tx_id"] = np.arange(len(df), dtype=np.int64)
    missing = set(TX_COLUMNS) - set(df.columns)
    if missing:
        raise SchemaError(f"transactions frame missing columns: {sorted(missing)}")
    for col, dtype in TX_COLUMNS.items():
        if dtype == "datetime64[ns]":
            df[col] = pd.to_datetime(df[col])
        else:
            df[col] = df[col].astype(dtype)
    return df[list(TX_COLUMNS)].sort_values(["timestamp", "tx_id"], kind="stable").reset_index(drop=True)


def validate_transactions(df: pd.DataFrame, n_accounts: int) -> None:
    missing = set(TX_COLUMNS) - set(df.columns)
    if missing:
        raise SchemaError(f"transactions frame missing columns: {sorted(missing)}")
    if df[["src", "dst"]].isna().any().any():
        raise SchemaError("src/dst contain nulls")
    lo = min(df["src"].min(), df["dst"].min())
    hi = max(df["src"].max(), df["dst"].max())
    if lo < 0 or hi >= n_accounts:
        raise SchemaError(f"account indices out of range [0, {n_accounts}): saw [{lo}, {hi}]")
    if (df["amount_usd"] < 0).any() or df["amount_usd"].isna().any():
        raise SchemaError("amount_usd must be non-negative and non-null")
    if not set(np.unique(df["is_laundering"])).issubset({0, 1}):
        raise SchemaError("is_laundering must be binary")
    if not df["timestamp"].is_monotonic_increasing:
        raise SchemaError("transactions must be sorted by timestamp")


def validate_accounts(df: pd.DataFrame) -> None:
    missing = set(ACCOUNT_COLUMNS) - set(df.columns)
    if missing:
        raise SchemaError(f"accounts frame missing columns: {sorted(missing)}")
    if not np.array_equal(df["account"].to_numpy(), np.arange(len(df))):
        raise SchemaError("accounts.account must be the dense range 0..n-1 in order")
    if df["account_id"].duplicated().any():
        raise SchemaError("accounts.account_id must be unique")


def derive_account_labels(transactions: pd.DataFrame, n_accounts: int) -> np.ndarray:
    """An account is positive if it is an endpoint of at least one laundering transaction."""
    labels = np.zeros(n_accounts, dtype=np.int8)
    bad = transactions.loc[transactions["is_laundering"] == 1, ["src", "dst"]].to_numpy()
    labels[np.unique(bad)] = 1
    return labels


def to_usd(amount: np.ndarray | pd.Series, currency: np.ndarray | pd.Series) -> np.ndarray:
    rates = pd.Series(currency).map(USD_RATES)
    if rates.isna().any():
        unknown = sorted(set(pd.Series(currency)[rates.isna()].astype(str)))
        raise SchemaError(f"Unknown currencies (add to USD_RATES): {unknown}")
    return np.asarray(amount, dtype=np.float64) * rates.to_numpy(dtype=np.float64)
