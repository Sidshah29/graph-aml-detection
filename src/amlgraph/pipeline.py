"""Stage 1 of every run: data -> graph -> features, cached under ``<run_dir>/``.

The prepared bundle is deterministic for a given config + seed, so expensive stages (structural
features, betweenness) are computed once and re-used by training, explanation and the demo app.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from amlgraph.config import RunConfig
from amlgraph.data import load_dataset, read_dataset, save_dataset
from amlgraph.data.schema import TransactionData
from amlgraph.features import tabular_features
from amlgraph.graph import TransactionGraph, build_graph, structural_features
from amlgraph.utils import timed, write_json

logger = logging.getLogger(__name__)


@dataclass
class Prepared:
    data: TransactionData
    graph: TransactionGraph
    tabular: pd.DataFrame
    structural: pd.DataFrame
    timings: dict[str, float]

    @property
    def labels(self) -> np.ndarray:
        return self.data.accounts["label"].to_numpy().astype(np.int64)

    @property
    def active(self) -> np.ndarray:
        return (self.tabular["out_n"].to_numpy() + self.tabular["in_n"].to_numpy()) > 0

    def account_typologies(self) -> pd.Series:
        """Map account -> sorted tuple of laundering typologies it took part in."""
        tx = self.data.transactions
        bad = tx.loc[tx["is_laundering"] == 1, ["src", "dst", "typology"]]
        long = pd.concat([bad[["src", "typology"]].set_axis(["acct", "typ"], axis=1),
                          bad[["dst", "typology"]].set_axis(["acct", "typ"], axis=1)])
        return long.groupby("acct")["typ"].agg(lambda s: tuple(sorted(set(map(str, s)))))

    def degree(self) -> np.ndarray:
        src, dst = self.graph.edge_index
        return np.bincount(src, minlength=self.graph.n_nodes) + np.bincount(dst, minlength=self.graph.n_nodes)


def prepare(cfg: RunConfig, reuse: bool = True) -> Prepared:
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    data_dir = run_dir / "data"
    if reuse and (data_dir / "transactions.parquet").exists():
        data = read_dataset(data_dir)
        logger.info("Loaded cached dataset from %s", data_dir)
    else:
        with timed("load/simulate dataset", logger) as t:
            data = load_dataset(cfg.data, seed=cfg.seed)
        timings["data"] = t["seconds"]
        save_dataset(data, data_dir)
    write_json(data.summary(), run_dir / "dataset_summary.json")

    with timed("build graph", logger) as t:
        graph = build_graph(data.transactions, data.n_accounts)
    timings["graph"] = t["seconds"]

    feat_path = run_dir / "features.parquet"
    if reuse and feat_path.exists():
        feats = pd.read_parquet(feat_path)
        tab = feats[[c for c in feats.columns if not c.startswith("g_")]]
        struct = feats[[c for c in feats.columns if c.startswith("g_")]]
        logger.info("Loaded cached features from %s", feat_path)
    else:
        with timed("tabular features", logger) as t:
            tab = tabular_features(data.transactions, data.accounts, cfg.features)
        timings["tabular_features"] = t["seconds"]
        with timed("structural features", logger) as t:
            struct = structural_features(
                graph, cfg.features.betweenness_samples, cfg.features.compute_betweenness, seed=cfg.seed
            )
        struct.index = tab.index
        timings["structural_features"] = t["seconds"]
        pd.concat([tab, struct], axis=1).to_parquet(feat_path)
    logger.info("Graph: %d nodes, %d collapsed edges; %d tabular + %d structural features",
                graph.n_nodes, graph.n_edges, tab.shape[1], struct.shape[1])
    return Prepared(data, graph, tab, struct, timings)
