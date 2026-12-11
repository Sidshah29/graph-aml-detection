"""Comparative benchmark harness.

For every seed: draw a fresh stratified node split, train every model on the same split, score
the same test nodes, and record operating-point metrics. Aggregates are reported as mean +/- std
across seeds, with percentile-bootstrap CIs and a paired bootstrap test for the headline
comparison on the first seed.

Models
    rules           threshold scenario engine (no training)
    xgb_tabular     XGBoost on tabular account features
    xgb_graph       XGBoost on tabular + structural graph features
    gnn_sage        DirSAGE (reverse message passing, edge-conditioned messages)
    gnn_gat         DirGAT (per-direction GATv2 attention with edge features)
Ablations (SAGE)
    sage_forward_only   messages along edge direction only (standard MPNN)
    sage_no_edge_attr   edge transaction summaries replaced by a constant
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from amlgraph.config import RunConfig
from amlgraph.evaluation.metrics import (
    best_f1_threshold,
    bootstrap_ci,
    evaluate_scores,
    paired_bootstrap_delta,
    recall_at_fpr,
    threshold_at_fpr,
)
from amlgraph.evaluation.splits import NodeSplit, make_split, split_summary
from amlgraph.models.gnn import GNNTrainer
from amlgraph.models.rules import RuleEngine
from amlgraph.models.xgb import XGBDetector
from amlgraph.pipeline import Prepared, prepare
from amlgraph.utils import seed_everything, write_json

logger = logging.getLogger(__name__)

MODEL_LABELS = {
    "rules": "Rule engine",
    "xgb_tabular": "XGBoost (tabular)",
    "xgb_graph": "XGBoost (tabular + graph features)",
    "gnn_sage": "DirSAGE GNN",
    "gnn_gat": "DirGAT GNN",
    "sage_forward_only": "SAGE ablation: forward-only messages",
    "sage_no_edge_attr": "SAGE ablation: no edge attributes",
}


def _train_models(
    prep: Prepared, cfg: RunConfig, split: NodeSplit, seed: int, ablations: bool
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    y = prep.labels
    tab, struct = prep.tabular, prep.structural
    both = pd.concat([tab, struct], axis=1)
    scores: dict[str, np.ndarray] = {}
    info: dict[str, dict] = defaultdict(dict)

    t = time.perf_counter()
    engine = RuleEngine(cfg.rules)
    scores["rules"] = engine.score(RuleEngine.prepare(tab, prep.data.transactions))
    info["rules"]["seconds"] = time.perf_counter() - t

    for name, frame in (("xgb_tabular", tab), ("xgb_graph", both)):
        t = time.perf_counter()
        det = XGBDetector(cfg.xgb, seed=seed).fit(
            frame.iloc[split.train], y[split.train], frame.iloc[split.val], y[split.val]
        )
        scores[name] = det.predict_proba(frame)
        info[name]["seconds"] = time.perf_counter() - t
        info[name]["best_iteration"] = int(det.model.best_iteration)
        info[name]["importance"] = det.feature_importance().head(25).to_dict()
        info[name]["detector"] = det

    node_x = both.to_numpy(np.float32) if cfg.gnn.use_graph_features else tab.to_numpy(np.float32)
    runs: list[tuple[str, str, dict]] = [(f"gnn_{a}", a, {}) for a in cfg.gnn.architectures]
    if ablations:
        runs += [
            ("sage_forward_only", "sage", {"reverse_edges": False}),
            ("sage_no_edge_attr", "sage", {"use_edge_features": False}),
        ]
    for name, arch, override in runs:
        gcfg = dataclasses.replace(cfg.gnn, **override)
        res = GNNTrainer(gcfg, arch, seed=seed).fit_predict(
            node_x, prep.graph.edge_index, prep.graph.edge_attr, y, split.train, split.val
        )
        scores[name] = res.scores
        info[name].update(seconds=res.train_seconds, best_epoch=res.best_epoch, history=res.history)
        if name == "gnn_sage":
            info[name]["embeddings"] = res.embeddings
    return scores, info


def _per_typology(y: np.ndarray, scores: np.ndarray, test: np.ndarray, typ: pd.Series, fpr: float) -> dict[str, float]:
    """Recall at ``fpr`` for positives of each typology (threshold set on all test negatives)."""
    yt, st = y[test], scores[test]
    thr = threshold_at_fpr(yt, st, fpr)
    out = {}
    exploded = typ.reindex(test).dropna().explode()
    for name, accts in exploded.groupby(exploded).groups.items():
        idx = np.asarray(exploded.loc[accts].index.unique())
        out[str(name)] = float((scores[idx] > thr).mean()) if len(idx) else float("nan")
    return out


def _degree_buckets(y: np.ndarray, scores: np.ndarray, test: np.ndarray, degree: np.ndarray, fpr: float) -> dict[str, float]:
    """Recall at ``fpr`` within degree buckets: does graph context help cold-start accounts?"""
    yt, st = y[test], scores[test]
    thr = threshold_at_fpr(yt, st, fpr)
    out = {}
    bins = [(1, 5), (6, 15), (16, 40), (41, 10**9)]
    for lo, hi in bins:
        idx = test[(degree[test] >= lo) & (degree[test] <= hi) & (y[test] == 1)]
        key = f"{lo}-{hi}" if hi < 10**9 else f"{lo}+"
        out[key] = float((scores[idx] > thr).mean()) if len(idx) else float("nan")
    return out


def run_benchmark(cfg: RunConfig, reuse: bool = True, ablations: bool = True) -> dict:
    seed_everything(cfg.seed)
    run_dir = Path(cfg.run_dir)
    prep = prepare(cfg, reuse=reuse)
    y = prep.labels
    active = prep.active
    typ = prep.account_typologies()
    degree = prep.degree()
    first_seen = prep.tabular["first_seen_day"].to_numpy()

    per_seed: list[pd.DataFrame] = []
    typology_rows, degree_rows, timing_rows = [], [], []
    first: dict = {}
    for i, seed in enumerate(cfg.eval.seeds):
        logger.info("==== seed %d (%d/%d) ====", seed, i + 1, len(cfg.eval.seeds))
        seed_everything(seed)
        split = make_split(y, active, cfg.split, seed, first_seen)
        if i == 0:
            logger.info("\n%s", split_summary(split, y).to_string(index=False))
        scores, info = _train_models(prep, cfg, split, seed, ablations)
        rows = []
        for name, s in scores.items():
            thr = best_f1_threshold(y[split.val], s[split.val])
            m = evaluate_scores(y[split.test], s[split.test], cfg.eval.fpr_targets, cfg.eval.precision_at_k, thr)
            rows.append({"model": name, "seed": seed, **m})
            typology_rows.append({"model": name, "seed": seed, **_per_typology(y, s, split.test, typ, 0.01)})
            degree_rows.append({"model": name, "seed": seed, **_degree_buckets(y, s, split.test, degree, 0.01)})
            timing_rows.append({"model": name, "seed": seed, "train_seconds": info[name].get("seconds", 0.0)})
        per_seed.append(pd.DataFrame(rows))
        if i == 0:
            first = {"split": split, "scores": scores, "info": info}

    results = pd.concat(per_seed, ignore_index=True)
    metric_cols = [c for c in results.columns if c not in {"model", "seed", "positive_rate"}]
    summary = results.groupby("model", sort=False)[metric_cols].agg(["mean", "std"])

    # Uncertainty on the first seed's test set.
    split, scores = first["split"], first["scores"]
    yt = y[split.test]
    ci = {
        name: {
            "pr_auc_ci": bootstrap_ci(yt, s[split.test], "pr_auc", cfg.eval.bootstrap, seed=cfg.seed),
            "recall@fpr0.01_ci": bootstrap_ci(yt, s[split.test], "recall_at_fpr", cfg.eval.bootstrap, seed=cfg.seed),
        }
        for name, s in scores.items()
    }
    best_gnn = max((m for m in scores if m.startswith("gnn_")),
                   key=lambda m: summary.loc[m, ("pr_auc", "mean")], default=None)
    comparisons = {}
    if best_gnn:
        for baseline in ("xgb_graph", "xgb_tabular", "rules"):
            comparisons[f"{best_gnn}_vs_{baseline}"] = paired_bootstrap_delta(
                yt, scores[best_gnn][split.test], scores[baseline][split.test], cfg.eval.bootstrap, seed=cfg.seed
            )

    typology = pd.DataFrame(typology_rows).groupby("model", sort=False).mean(numeric_only=True).drop(columns="seed")
    degree_df = pd.DataFrame(degree_rows).groupby("model", sort=False).mean(numeric_only=True).drop(columns="seed")
    timing = pd.DataFrame(timing_rows).groupby("model", sort=False)["train_seconds"].mean()

    # Persist -----------------------------------------------------------------------------
    run_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(run_dir / "results_per_seed.csv", index=False)
    flat = summary.copy()
    flat.columns = [f"{a}_{b}" for a, b in flat.columns]
    flat.to_csv(run_dir / "results_summary.csv")
    typology.to_csv(run_dir / "recall_by_typology.csv")
    degree_df.to_csv(run_dir / "recall_by_degree.csv")
    score_frame = pd.DataFrame({f"score_{k}": v for k, v in scores.items()})
    score_frame.insert(0, "account", np.arange(len(y)))
    score_frame["label"] = y
    score_frame["split"] = "inactive"
    for name, idx in (("train", split.train), ("val", split.val), ("test", split.test)):
        score_frame.loc[idx, "split"] = name
    score_frame.to_parquet(run_dir / "scores.parquet", index=False)
    if "gnn_sage" in first["info"] and "embeddings" in first["info"]["gnn_sage"]:
        np.save(run_dir / "sage_embeddings.npy", first["info"]["gnn_sage"]["embeddings"].astype(np.float32))
    xgb_det = first["info"]["xgb_graph"]["detector"]
    xgb_det.model.save_model(run_dir / "xgb_graph.json")
    write_json({"features": xgb_det.feature_names}, run_dir / "xgb_graph_features.json")

    metrics = {
        "config": cfg.to_dict(),
        "dataset": prep.data.summary(),
        "graph": {"nodes": prep.graph.n_nodes, "edges": prep.graph.n_edges,
                  "active_nodes": int(active.sum())},
        "split": split_summary(split, y).to_dict("records"),
        "timings": {**prep.timings, **timing.to_dict()},
        "summary": {m: {c: {"mean": float(summary.loc[m, (c, "mean")]), "std": float(summary.loc[m, (c, "std")])}
                        for c in metric_cols} for m in summary.index},
        "bootstrap_ci_seed0": ci,
        "paired_comparisons_seed0": comparisons,
        "recall_by_typology@fpr0.01": typology.to_dict("index"),
        "recall_by_degree@fpr0.01": degree_df.to_dict("index"),
        "xgb_graph_importance": first["info"]["xgb_graph"]["importance"],
        "gnn_history_seed0": {k: v["history"] for k, v in first["info"].items() if "history" in v},
        "recall_at_fpr_check": {m: recall_at_fpr(yt, s[split.test], 0.01)[2] for m, s in scores.items()},
    }
    write_json(metrics, run_dir / "metrics.json")
    from amlgraph.evaluation.report import write_report

    write_report(metrics, scores, y, split, run_dir)
    logger.info("Benchmark complete -> %s", run_dir)
    return metrics
