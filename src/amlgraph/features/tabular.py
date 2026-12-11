"""Account-level tabular features - what a conventional (non-graph) AML system sees.

Each account is described only by its *own* transaction history: volumes, velocity, amount
patterns, channel mix, timing, and flow-through behaviour. Counterparties appear only as counts;
nothing about *who* they are or how they are connected is used. That restriction is the whole
point of the baseline: anything the graph models gain over it is signal carried by topology.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from amlgraph.config import FeatureConfig
from amlgraph.data.schema import PAYMENT_FORMATS


def _side_stats(tx: pd.DataFrame, key: str, other: str, prefix: str, threshold: float, band: float) -> pd.DataFrame:
    usd = tx["amount_usd"]
    frame = pd.DataFrame(
        {
            "acct": tx[key].to_numpy(),
            "other": tx[other].to_numpy(),
            "usd": usd.to_numpy(),
            "log_usd": np.log1p(usd.to_numpy()),
            "near": ((usd >= (1 - band) * threshold) & (usd < threshold)).to_numpy(),
            "over": (usd >= threshold).to_numpy(),
            "round": (np.mod(tx["amount_paid"].to_numpy(), 100.0) == 0),
            "xcur": (tx["currency_paid"].astype(str) != tx["currency_received"].astype(str)).to_numpy(),
            "xbank": tx["xbank"].to_numpy(),
        }
    )
    g = frame.groupby("acct")
    out = pd.DataFrame(
        {
            "n": g.size(),
            "usd_sum": g["usd"].sum(),
            "usd_mean": g["usd"].mean(),
            "usd_median": g["usd"].median(),
            "usd_max": g["usd"].max(),
            "log_usd_std": g["log_usd"].std(),
            "unique_cp": g["other"].nunique(),
            "n_near_threshold": g["near"].sum(),
            "frac_near_threshold": g["near"].mean(),
            "n_over_threshold": g["over"].sum(),
            "frac_round": g["round"].mean(),
            "frac_cross_currency": g["xcur"].mean(),
            "frac_cross_bank": g["xbank"].mean(),
        }
    )
    out["tx_per_cp"] = out["n"] / out["unique_cp"]
    out.columns = [f"{prefix}_{c}" for c in out.columns]
    return out


def _format_shares(tx: pd.DataFrame, key: str, prefix: str) -> pd.DataFrame:
    counts = pd.crosstab(tx[key], tx["payment_format"].astype(str))
    shares = counts.div(counts.sum(axis=1), axis=0)
    shares = shares.reindex(columns=list(PAYMENT_FORMATS), fill_value=0.0)
    shares.columns = [f"{prefix}_share_{c.lower().replace(' ', '_')}" for c in shares.columns]
    return shares


def _temporal(tx: pd.DataFrame, window_hours: float) -> pd.DataFrame:
    t0 = tx["timestamp"].min()
    hours = ((tx["timestamp"] - t0) / pd.Timedelta(hours=1)).to_numpy()
    events = pd.DataFrame(
        {
            "acct": np.concatenate([tx["src"].to_numpy(), tx["dst"].to_numpy()]),
            "h": np.concatenate([hours, hours]),
            "is_in": np.concatenate([np.zeros(len(tx), bool), np.ones(len(tx), bool)]),
            "usd": np.concatenate([tx["amount_usd"].to_numpy()] * 2),
        }
    )
    self_tx = np.concatenate([(tx["src"] == tx["dst"]).to_numpy()] * 2)
    events = events[~self_tx].sort_values(["acct", "h"], kind="stable")
    g = events.groupby("acct")
    day = np.floor(events["h"] / 24.0)
    hour_of_day = np.mod(events["h"], 24.0)
    events = events.assign(day=day, night=(hour_of_day < 5).to_numpy())
    per_day = events.groupby(["acct", "day"]).size()
    gaps = g["h"].diff()

    # Flow-through: outgoing value sent within `window_hours` of the most recent inflow.
    last_in = events["h"].where(events["is_in"]).groupby(events["acct"]).ffill()
    forwarded = (~events["is_in"]) & ((events["h"] - last_in) <= window_hours)
    fwd_usd = events["usd"].where(forwarded, 0.0).groupby(events["acct"]).sum()
    in_usd = events["usd"].where(events["is_in"], 0.0).groupby(events["acct"]).sum()
    out_usd = events["usd"].where(~events["is_in"], 0.0).groupby(events["acct"]).sum()

    span = g["h"].max() - g["h"].min()
    out = pd.DataFrame(
        {
            "active_days": per_day.groupby(level=0).size(),
            "max_tx_per_day": per_day.groupby(level=0).max(),
            "mean_tx_per_active_day": per_day.groupby(level=0).mean(),
            "median_gap_hours": gaps.groupby(events["acct"]).median(),
            "min_gap_hours": gaps.groupby(events["acct"]).min(),
            "frac_night": events.groupby("acct")["night"].mean(),
            "first_seen_day": g["h"].min() / 24.0,
            "activity_span_days": span / 24.0,
            "pass_through_ratio": (fwd_usd / in_usd.replace(0, np.nan)).clip(upper=2.0),
            "net_flow_ratio": (in_usd - out_usd) / (in_usd + out_usd).replace(0, np.nan),
        }
    )
    return out


def tabular_features(tx: pd.DataFrame, accounts: pd.DataFrame, cfg: FeatureConfig | None = None) -> pd.DataFrame:
    """Compute the account x feature matrix (index = dense account id, no missing rows)."""
    cfg = cfg or FeatureConfig()
    bank = accounts["bank"].to_numpy()
    tx = tx.assign(xbank=bank[tx["src"].to_numpy()] != bank[tx["dst"].to_numpy()])
    parts = [
        _side_stats(tx, "src", "dst", "out", cfg.reporting_threshold_usd, cfg.near_threshold_band),
        _side_stats(tx, "dst", "src", "in", cfg.reporting_threshold_usd, cfg.near_threshold_band),
        _format_shares(tx, "src", "out"),
        _format_shares(tx, "dst", "in"),
        _temporal(tx, cfg.pass_through_window_hours),
    ]
    feats = pd.concat(parts, axis=1)
    feats["self_tx_count"] = tx.loc[tx["src"] == tx["dst"]].groupby("src").size()
    currencies = pd.concat(
        [
            tx[["src", "currency_paid"]].set_axis(["acct", "cur"], axis=1),
            tx[["dst", "currency_received"]].set_axis(["acct", "cur"], axis=1),
        ]
    )
    feats["n_currencies"] = currencies.astype({"cur": str}).groupby("acct")["cur"].nunique()
    feats = feats.reindex(np.arange(len(accounts)))
    feats = feats.fillna(0.0).astype(np.float32)
    feats.index.name = "account"
    return feats
