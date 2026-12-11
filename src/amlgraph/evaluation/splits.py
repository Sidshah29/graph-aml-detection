"""Train / validation / test node splits.

``stratified``  random split preserving the positive rate (transductive node classification:
                the graph structure of every node is visible, labels of val/test nodes are not).
``temporal``    nodes are ordered by when they first transact; the earliest go to train and the
                latest to test. Harder and closer to deployment, where the model scores accounts
                it has never seen labels for.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from amlgraph.config import SplitConfig


@dataclass
class NodeSplit:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def masks(self, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        out = []
        for idx in (self.train, self.val, self.test):
            m = np.zeros(n, dtype=bool)
            m[idx] = True
            out.append(m)
        return tuple(out)  # type: ignore[return-value]


def make_split(
    labels: np.ndarray,
    active: np.ndarray,
    cfg: SplitConfig,
    seed: int,
    first_seen: np.ndarray | None = None,
) -> NodeSplit:
    """Split the *active* nodes (accounts with at least one transaction)."""
    nodes = np.flatnonzero(active)
    y = labels[nodes]
    test_frac = 1.0 - cfg.train_frac - cfg.val_frac
    if cfg.strategy == "stratified":
        train, rest = train_test_split(nodes, train_size=cfg.train_frac, stratify=y, random_state=seed)
        rel_val = cfg.val_frac / (cfg.val_frac + test_frac)
        val, test = train_test_split(rest, train_size=rel_val, stratify=labels[rest], random_state=seed)
    elif cfg.strategy == "temporal":
        if first_seen is None:
            raise ValueError("temporal split needs first_seen")
        order = nodes[np.argsort(first_seen[nodes] + np.random.default_rng(seed).uniform(0, 1e-6, len(nodes)))]
        a = int(len(order) * cfg.train_frac)
        b = int(len(order) * (cfg.train_frac + cfg.val_frac))
        train, val, test = order[:a], order[a:b], order[b:]
    else:
        raise ValueError(f"unknown split strategy {cfg.strategy!r}")
    return NodeSplit(np.sort(train), np.sort(val), np.sort(test))


def split_summary(split: NodeSplit, labels: np.ndarray) -> pd.DataFrame:
    rows = []
    for name, idx in (("train", split.train), ("val", split.val), ("test", split.test)):
        rows.append({"split": name, "nodes": len(idx), "positives": int(labels[idx].sum()),
                     "positive_rate": float(labels[idx].mean())})
    return pd.DataFrame(rows)
