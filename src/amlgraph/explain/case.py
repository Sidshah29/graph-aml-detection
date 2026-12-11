"""Analyst-facing case files for flagged accounts.

An alert is only useful if an investigator can see *why* it fired. For one account this builds:

* model scores from every detector in the run, and the account's alert rank;
* the scenario rules it triggers;
* exact TreeSHAP attributions from the graph-feature XGBoost model (top drivers, signed);
* an **evidence subgraph**: the 2-hop directed neighbourhood, pruned to the counterparties the GNN
  scores highest, with the underlying transactions - the structure an investigator would draw by hand;
* a templated narrative summary suitable as the starting point of a suspicious-activity write-up.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import xgboost as xgb

from amlgraph.models.rules import RuleEngine

FEATURE_TEXT = {
    "pass_through_ratio": "share of incoming value forwarded within 48h",
    "net_flow_ratio": "net in/out flow balance",
    "g_max_2path_multiplicity_out": "parallel 2-hop routes to a single destination (scatter-gather)",
    "g_max_2path_multiplicity_in": "parallel 2-hop routes from a single source (gather-scatter)",
    "g_cycles_3": "directed 3-cycles through the account",
    "g_cycles_4": "directed 4-cycles through the account",
    "g_out_nbr_frac_low_degree": "share of payees that are thinly-connected accounts",
    "g_in_nbr_frac_low_degree": "share of payers that are thinly-connected accounts",
    "out_n_near_threshold": "payments just under the reporting threshold",
    "in_n_near_threshold": "receipts just under the reporting threshold",
    "g_reverse_pagerank": "upstream (funding-source) centrality",
    "g_pagerank": "downstream centrality",
    "g_betweenness": "brokerage position between communities",
}


@dataclass
class CaseFile:
    account: int
    account_id: str
    label: int | None
    scores: dict[str, float]
    rank: dict[str, int]
    rules_fired: list[str]
    top_drivers: list[dict]
    subgraph_nodes: list[dict]
    subgraph_edges: list[dict]
    narrative: str
    stats: dict[str, float] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)


def _drivers(model_path: Path, feature_names: list[str], row: pd.DataFrame, k: int) -> list[dict]:
    booster = xgb.Booster()
    booster.load_model(model_path)
    contrib = booster.predict(xgb.DMatrix(row[feature_names], feature_names=feature_names), pred_contribs=True)[0]
    s = pd.Series(contrib[:-1], index=feature_names)
    top = s.reindex(s.abs().sort_values(ascending=False).index).head(k)
    return [
        {"feature": f, "value": float(row[f].iloc[0]), "contribution": float(c),
         "meaning": FEATURE_TEXT.get(f, f.removeprefix("g_").replace("_", " "))}
        for f, c in top.items()
    ]


def evidence_subgraph(
    tx: pd.DataFrame, account: int, node_scores: np.ndarray, hops: int = 2, max_nodes: int = 25
) -> tuple[list[int], pd.DataFrame, dict[str, int]]:
    """k-hop neighbourhood (both directions): direct counterparties first, then the highest-scoring
    2-hop accounts, plus unpruned counts of how much of the neighbourhood is high-risk."""
    pair = tx[["src", "dst"]].drop_duplicates()
    g = nx.from_pandas_edgelist(pair, "src", "dst", create_using=nx.DiGraph)
    if account not in g:
        return [account], tx.iloc[0:0], {"direct_counterparties": 0, "two_hop": 0, "two_hop_high_risk": 0}
    und = g.to_undirected(as_view=True)
    direct = set(und.neighbors(account))
    full = set(nx.single_source_shortest_path_length(und, account, cutoff=hops)) - {account}
    context = {
        "direct_counterparties": len(direct),
        "direct_high_risk": int(sum(node_scores[v] >= 0.5 for v in direct)),
        "two_hop": len(full),
        "two_hop_high_risk": int(sum(node_scores[v] >= 0.5 for v in full)),
    }
    # For display, keep the direct counterparties and 2-hop accounts with the highest scores.
    ranked = sorted(full, key=lambda v: (v not in direct, -node_scores[v]))[: max_nodes - 1]
    nodes = [account, *ranked]
    keep = set(nodes)
    edges = tx[tx["src"].isin(keep) & tx["dst"].isin(keep) & (tx["src"] != tx["dst"])]
    return nodes, edges, context


def build_case(run_dir: str | Path, account: int, score_model: str = "gnn_gat", top_k: int = 8) -> CaseFile:
    run_dir = Path(run_dir)
    tx = pd.read_parquet(run_dir / "data" / "transactions.parquet")
    accounts = pd.read_parquet(run_dir / "data" / "accounts.parquet")
    feats = pd.read_parquet(run_dir / "features.parquet")
    scores = pd.read_parquet(run_dir / "scores.parquet")
    feature_names = json.loads((run_dir / "xgb_graph_features.json").read_text())["features"]

    score_cols = [c for c in scores.columns if c.startswith("score_")]
    acct_scores = {c.removeprefix("score_"): float(scores.at[account, c]) for c in score_cols}
    ranks = {c.removeprefix("score_"): int((scores[c] > scores.at[account, c]).sum() + 1) for c in score_cols}
    model_col = f"score_{score_model}" if f"score_{score_model}" in scores else score_cols[0]

    prepared = RuleEngine.prepare(feats, tx)
    fired_row = RuleEngine().fired(prepared.loc[[account]]).iloc[0]
    rules = [r for r, v in fired_row.items() if v]
    drivers = _drivers(run_dir / "xgb_graph.json", feature_names, feats.loc[[account]], top_k)

    nodes, edges, context = evidence_subgraph(tx, account, scores[model_col].to_numpy())
    node_rows = [
        {"account": int(n), "account_id": accounts.at[n, "account_id"], "score": float(scores.at[n, model_col]),
         "label": int(accounts.at[n, "label"]), "focal": bool(n == account)}
        for n in nodes
    ]
    edge_rows = [
        {"src": int(r.src), "dst": int(r.dst), "timestamp": str(r.timestamp), "amount_usd": float(r.amount_usd),
         "format": str(r.payment_format), "laundering": int(r.is_laundering)}
        for r in edges.sort_values("timestamp").itertuples()
    ]
    own = tx[(tx["src"] == account) | (tx["dst"] == account)]
    stats = {
        "n_transactions": int(len(own)),
        "in_usd": float(own.loc[own["dst"] == account, "amount_usd"].sum()),
        "out_usd": float(own.loc[own["src"] == account, "amount_usd"].sum()),
        "first_seen": str(own["timestamp"].min()),
        "last_seen": str(own["timestamp"].max()),
        **context,
    }
    case = CaseFile(
        account=int(account),
        account_id=str(accounts.at[account, "account_id"]),
        label=int(accounts.at[account, "label"]),
        scores=acct_scores,
        rank=ranks,
        rules_fired=rules,
        top_drivers=drivers,
        subgraph_nodes=node_rows,
        subgraph_edges=edge_rows,
        narrative="",
        stats=stats,
    )
    case.narrative = narrative(case, model_col.removeprefix("score_"))
    return case


def narrative(case: CaseFile, model: str) -> str:
    s = case.stats
    up = [d for d in case.top_drivers if d["contribution"] > 0][:3]
    parts = [
        f"Account {case.account_id} is ranked #{case.rank.get(model, 0)} by the {model} model "
        f"(score {case.scores.get(model, 0):.3f}).",
        f"Between {s['first_seen'][:10]} and {s['last_seen'][:10]} it made or received {s['n_transactions']} "
        f"transactions: ${s['in_usd']:,.0f} in and ${s['out_usd']:,.0f} out.",
    ]
    xgb = case.scores.get("xgb_graph")
    if xgb is not None and xgb < 0.5 <= case.scores.get(model, 0):
        parts.append(f"On its own history the account looks ordinary (feature-based XGBoost score {xgb:.3f}); "
                     "the alert is driven by who it transacts with.")
    elif up:
        parts.append("Feature-level risk drivers: " + "; ".join(f"{d['meaning']} ({d['value']:.2f})" for d in up) + ".")
    parts.append("Scenario rules triggered: " + ", ".join(case.rules_fired) + "." if case.rules_fired
                 else "No threshold scenario fired.")
    if s.get("direct_counterparties"):
        parts.append(f"{s['direct_high_risk']} of its {s['direct_counterparties']} direct counterparties and "
                     f"{s['two_hop_high_risk']} of {s['two_hop']} accounts within two hops score ≥ 0.5.")
    return " ".join(parts)
