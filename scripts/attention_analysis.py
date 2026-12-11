"""Where does DirGAT look? Attention mass on laundering vs legitimate edges.

Camouflaged laundering accounts mix a few laundering transfers into an otherwise normal history,
so per-account aggregates dilute the signal. If the attention model is working as claimed, it
should concentrate attention on the laundering edges of those accounts, even though edge labels
are never shown to it. This script retrains DirGAT on the seed-0 split of a finished run and
measures exactly that, for both the incoming and the outgoing attention channel of the first layer.

    python scripts/attention_analysis.py --run-config configs/default.yaml
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from amlgraph.config import load_config
from amlgraph.evaluation.splits import make_split
from amlgraph.models.gnn import GNNTrainer
from amlgraph.pipeline import prepare
from amlgraph.utils import seed_everything, setup_logging, write_json


def edge_labels(tx: pd.DataFrame, edge_index: np.ndarray) -> np.ndarray:
    lab = (tx[tx["src"] != tx["dst"]].groupby(["src", "dst"])["is_laundering"].max())
    idx = pd.MultiIndex.from_arrays([edge_index[0], edge_index[1]])
    return lab.reindex(idx).fillna(0).to_numpy().astype(bool)


def concentration(alpha: np.ndarray, recv: np.ndarray, bad: np.ndarray, nodes: np.ndarray) -> dict[str, float]:
    """For each node with mixed laundering/legitimate edges in this channel, compare the attention
    share on laundering edges with their count share (the uniform-attention baseline)."""
    frame = pd.DataFrame({"recv": recv, "a": alpha, "bad": bad})
    frame = frame[frame["recv"].isin(nodes)]
    g = frame.groupby("recv")
    stats = pd.DataFrame({
        "att_share": g.apply(lambda d: d.loc[d["bad"], "a"].sum() / d["a"].sum(), include_groups=False),
        "count_share": g["bad"].mean(),
        "n_edges": g.size(),
    })
    mixed = stats[(stats["count_share"] > 0) & (stats["count_share"] < 1)]
    ratio = mixed["att_share"] / mixed["count_share"]
    return {
        "nodes_with_mixed_edges": int(len(mixed)),
        "mean_count_share": float(mixed["count_share"].mean()),
        "mean_attention_share": float(mixed["att_share"].mean()),
        "median_lift": float(ratio.median()),
        "frac_nodes_attention_above_uniform": float((mixed["att_share"] > mixed["count_share"]).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-config", default="configs/default.yaml")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    setup_logging("INFO")
    cfg = load_config(args.run_config)
    prep = prepare(cfg, reuse=True)
    y = prep.labels
    seed = cfg.eval.seeds[0]
    seed_everything(seed)
    split = make_split(y, prep.active, cfg.split, seed, prep.tabular["first_seen_day"].to_numpy())
    trainer = GNNTrainer(cfg.gnn, "gat", seed=seed)
    trainer.fit_predict(prep.tabular.to_numpy(np.float32), prep.graph.edge_index, prep.graph.edge_attr,
                        y, split.train, split.val)
    layer = trainer.model.convs[0]
    bad = edge_labels(prep.data.transactions, prep.graph.edge_index)
    src, dst = prep.graph.edge_index
    a_in = layer.att_in.last_attention.mean(dim=1).numpy()
    a_out = layer.att_out.last_attention.mean(dim=1).numpy()
    test_pos = split.test[y[split.test] == 1]
    result = {
        "edges": int(len(bad)),
        "laundering_edges": int(bad.sum()),
        "test_positive_accounts": int(len(test_pos)),
        "incoming_channel": concentration(a_in, dst, bad, test_pos),
        "outgoing_channel": concentration(a_out, src, bad, test_pos),
    }
    print(pd.DataFrame({k: v for k, v in result.items() if isinstance(v, dict)}).round(3).to_string())
    write_json(result, args.out or (cfg.run_dir / "attention_analysis.json"))


if __name__ == "__main__":
    main()
