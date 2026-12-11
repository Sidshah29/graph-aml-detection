"""Transaction-graph construction.

Two representations are produced from the same transaction frame:

* ``TransactionGraph`` - a *collapsed* directed graph (one edge per ordered account pair) stored as
  numpy arrays, with edge attributes that summarise every underlying transaction (count, volume,
  channel mix, timing). This is what the structural features and the GNNs consume; it keeps the
  multigraph's volume signal while being cheap to propagate over.
* ``networkx.MultiDiGraph`` - the full timestamped multigraph, used for evidence-subgraph
  extraction, visualisation and export. Built vectorised (``add_edges_from``), never row-by-row.

Self-transfers (``src == dst``, e.g. reinvestment) are kept in the transaction-level features but
excluded from the structural graph, where they would only add self-loops.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp

EDGE_FEATURES = [
    "log_n_tx",
    "log_total_usd",
    "log_mean_usd",
    "std_log_usd",
    "frac_wire",
    "frac_ach",
    "frac_cash",
    "frac_bitcoin",
    "frac_cross_currency",
    "active_span_days",
    "first_seen_frac",
]


@dataclass
class TransactionGraph:
    n_nodes: int
    edge_index: np.ndarray  # shape (2, E), int64, src -> dst
    edge_attr: np.ndarray  # shape (E, len(EDGE_FEATURES)), float32
    edge_attr_names: list[str]

    @property
    def n_edges(self) -> int:
        return self.edge_index.shape[1]

    def adjacency(self, weight: str | None = None) -> sp.csr_matrix:
        """Sparse adjacency ``A[u, v]`` (binary, or weighted by an edge-attribute column)."""
        if weight is None:
            data = np.ones(self.n_edges, dtype=np.float64)
        else:
            data = self.edge_attr[:, self.edge_attr_names.index(weight)].astype(np.float64)
        src, dst = self.edge_index
        return sp.csr_matrix((data, (src, dst)), shape=(self.n_nodes, self.n_nodes))

    def to_networkx(self) -> nx.DiGraph:
        g = nx.DiGraph()
        g.add_nodes_from(range(self.n_nodes))
        g.add_edges_from(zip(self.edge_index[0].tolist(), self.edge_index[1].tolist(), strict=True))
        return g


def build_graph(tx: pd.DataFrame, n_accounts: int) -> TransactionGraph:
    """Collapse the transaction multigraph into an attributed simple directed graph."""
    t0, t1 = tx["timestamp"].min(), tx["timestamp"].max()
    horizon = max((t1 - t0) / pd.Timedelta(days=1), 1e-9)
    fmt = tx["payment_format"].astype(str)
    frame = pd.DataFrame(
        {
            "src": tx["src"].to_numpy(),
            "dst": tx["dst"].to_numpy(),
            "usd": tx["amount_usd"].to_numpy(),
            "log_usd": np.log1p(tx["amount_usd"].to_numpy()),
            "wire": (fmt == "Wire").to_numpy(),
            "ach": (fmt == "ACH").to_numpy(),
            "cash": (fmt == "Cash").to_numpy(),
            "btc": (fmt == "Bitcoin").to_numpy(),
            "xcur": (tx["currency_paid"].astype(str) != tx["currency_received"].astype(str)).to_numpy(),
            "day": ((tx["timestamp"] - t0) / pd.Timedelta(days=1)).to_numpy(),
        }
    )
    frame = frame[frame["src"] != frame["dst"]]
    agg = frame.groupby(["src", "dst"], sort=True).agg(
        n=("usd", "size"),
        total=("usd", "sum"),
        mean=("usd", "mean"),
        std_log=("log_usd", "std"),
        wire=("wire", "mean"),
        ach=("ach", "mean"),
        cash=("cash", "mean"),
        btc=("btc", "mean"),
        xcur=("xcur", "mean"),
        first=("day", "min"),
        last=("day", "max"),
    )
    src = agg.index.get_level_values(0).to_numpy(dtype=np.int64)
    dst = agg.index.get_level_values(1).to_numpy(dtype=np.int64)
    attr = np.column_stack(
        [
            np.log1p(agg["n"].to_numpy()),
            np.log1p(agg["total"].to_numpy()),
            np.log1p(agg["mean"].to_numpy()),
            agg["std_log"].fillna(0.0).to_numpy(),
            agg["wire"].to_numpy(),
            agg["ach"].to_numpy(),
            agg["cash"].to_numpy(),
            agg["btc"].to_numpy(),
            agg["xcur"].to_numpy(),
            (agg["last"] - agg["first"]).to_numpy(),
            (agg["first"] / horizon).to_numpy(),
        ]
    ).astype(np.float32)
    return TransactionGraph(n_accounts, np.vstack([src, dst]), attr, list(EDGE_FEATURES))


def to_multigraph(tx: pd.DataFrame, accounts: pd.DataFrame | None = None) -> nx.MultiDiGraph:
    """Full timestamped multigraph (one edge per transaction)."""
    g = nx.MultiDiGraph()
    if accounts is not None:
        g.add_nodes_from(
            (int(a), {"account_id": aid, "bank": int(b)})
            for a, aid, b in accounts[["account", "account_id", "bank"]].itertuples(index=False)
        )
    cols = ["src", "dst", "tx_id", "timestamp", "amount_usd", "payment_format", "is_laundering"]
    records = tx[cols].to_dict("records")
    g.add_edges_from(
        (
            r["src"],
            r["dst"],
            r["tx_id"],
            {
                "timestamp": r["timestamp"],
                "amount_usd": r["amount_usd"],
                "payment_format": r["payment_format"],
                "is_laundering": r["is_laundering"],
            },
        )
        for r in records
    )
    return g
