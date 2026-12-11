"""Robustness sweep: how does each detector degrade as launderers hide better?

Varies one simulator knob at a time (blend-in strength, structuring rate) on a smaller world and
records test PR-AUC / recall@1%FPR for the rule engine, both XGBoost variants and DirSAGE.

    python scripts/robustness_sweep.py --out docs/results/robustness.csv
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
from pathlib import Path

import pandas as pd

from amlgraph.config import load_config
from amlgraph.evaluation.benchmark import _train_models
from amlgraph.evaluation.metrics import evaluate_scores
from amlgraph.evaluation.splits import make_split
from amlgraph.pipeline import prepare
from amlgraph.utils import seed_everything, setup_logging

logger = logging.getLogger("sweep")

SWEEPS = {
    "blend_in": [0.0, 0.5, 1.0],
    "structuring_prob": [0.0, 0.45, 0.9],
    "mule_reuse_prob": [0.0, 0.55, 0.9],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--accounts", type=int, default=8000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--out", default="artifacts/robustness.csv")
    args = parser.parse_args()
    setup_logging("WARNING")
    rows = []
    for knob, values in SWEEPS.items():
        for value in values:
            cfg = load_config(args.config, [
                f"name=sweep-{knob}-{value}", f"data.simulator.{knob}={value}",
                f"data.simulator.n_accounts={args.accounts}",
                f"data.simulator.n_schemes={int(220 * args.accounts / 20000)}",
                "gnn.architectures=[sage]", "features.betweenness_samples=32",
            ])
            prep = prepare(cfg, reuse=True)
            y = prep.labels
            for seed in args.seeds:
                seed_everything(seed)
                split = make_split(y, prep.active, cfg.split, seed)
                scores, _ = _train_models(prep, dataclasses.replace(cfg), split, seed, ablations=False)
                for model, s in scores.items():
                    m = evaluate_scores(y[split.test], s[split.test], [0.01], [100])
                    rows.append({"knob": knob, "value": value, "seed": seed, "model": model,
                                 "pr_auc": m["pr_auc"], "recall@fpr0.01": m["recall@fpr0.01"]})
                    print(f"{knob}={value} seed={seed} {model:<12} PR-AUC {m['pr_auc']:.3f}")
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    summary = out.groupby(["knob", "value", "model"])[["pr_auc", "recall@fpr0.01"]].mean().unstack("model")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
