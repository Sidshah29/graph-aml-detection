"""Robustness sweep: how does each detector degrade as launderers hide better?

Varies one simulator knob at a time (blend-in strength, structuring share, mule reuse) on a smaller world and
records test PR-AUC / recall@1%FPR for the rule engine, both XGBoost variants and DirSAGE.

    python scripts/robustness_sweep.py --out docs/results/robustness.csv
    python scripts/robustness_sweep.py --plot-only --out docs/results/robustness.csv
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


def plot(csv: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from amlgraph.evaluation.report import INK, INK2, LABELS, PALETTE, _style

    df = pd.read_csv(csv)
    agg = df.groupby(["knob", "value", "model"])["pr_auc"].agg(["mean", "std"]).reset_index()
    titles = {"blend_in": "Blend-in strength", "structuring_prob": "Share of structured schemes",
              "mule_reuse_prob": "Mule reuse probability"}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), dpi=150, sharey=True)
    for ax, knob in zip(axes, titles, strict=True):
        sub = agg[agg["knob"] == knob]
        for model in ["rules", "xgb_tabular", "xgb_graph", "gnn_sage"]:
            m = sub[sub["model"] == model]
            ax.plot(m["value"], m["mean"], marker="o", markersize=5, linewidth=2, color=PALETTE[model],
                    label=LABELS[model])
        ax.set_title(titles[knob], color=INK, fontsize=10, loc="left")
        ax.set_xticks(sorted(sub["value"].unique()))
        _style(ax)
    axes[0].set_ylabel("Test PR-AUC (mean of 2 seeds)", color=INK)
    axes[0].set_ylim(0, 1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = Path(csv).with_suffix(".png")
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--accounts", type=int, default=8000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--out", default="artifacts/robustness.csv")
    parser.add_argument("--plot-only", action="store_true", help="only re-plot an existing CSV")
    args = parser.parse_args()
    if args.plot_only:
        print(plot(args.out))
        return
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
    print(plot(args.out))


if __name__ == "__main__":
    main()
