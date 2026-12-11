"""Markdown report + static figures for a benchmark run.

Figures follow a fixed categorical order per model (colour follows the model, never its rank),
thin marks, a recessive grid and direct labels, so they read correctly in a README.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from amlgraph.evaluation.splits import NodeSplit  # noqa: E402

PALETTE = {
    "rules": "#257de0",
    "xgb_tabular": "#f47230",
    "xgb_graph": "#00b894",
    "gnn_sage": "#6a4ce2",
    "gnn_gat": "#ec4647",
    "sage_forward_only": "#ee7fac",
    "sage_no_edge_attr": "#f2a600",
}
LABELS = {
    "rules": "Rule engine",
    "xgb_tabular": "XGBoost · tabular",
    "xgb_graph": "XGBoost · tabular + graph",
    "gnn_sage": "DirSAGE",
    "gnn_gat": "DirGAT",
    "sage_forward_only": "SAGE · forward-only",
    "sage_no_edge_attr": "SAGE · no edge attrs",
}
MAIN = ["rules", "xgb_tabular", "xgb_graph", "gnn_sage", "gnn_gat"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _fig_pr(scores: dict[str, np.ndarray], y: np.ndarray, split: NodeSplit, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    yt = y[split.test]
    for name in [m for m in MAIN if m in scores]:
        p, r, _ = precision_recall_curve(yt, scores[name][split.test])
        ax.plot(r, p, color=PALETTE[name], linewidth=2, label=LABELS[name])
    ax.axhline(yt.mean(), color=INK2, linestyle=":", linewidth=1)
    ax.text(0.99, yt.mean() + 0.015, "prevalence", color=INK2, fontsize=8, ha="right")
    ax.set_xlabel("Recall", color=INK)
    ax.set_ylabel("Precision", color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall on held-out accounts (seed 0)", color=INK, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.47, 0.19))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fig_recall_at_fpr(summary: dict, fprs: list[float], path: Path) -> None:
    models = [m for m in MAIN if m in summary]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    width = 0.8 / len(models)
    x = np.arange(len(fprs))
    for i, m in enumerate(models):
        means = [summary[m][f"recall@fpr{f:g}"]["mean"] for f in fprs]
        stds = [summary[m][f"recall@fpr{f:g}"]["std"] for f in fprs]
        pos = x - 0.4 + width * (i + 0.5)
        ax.bar(pos, means, width * 0.9, color=PALETTE[m], label=LABELS[m], edgecolor="white", linewidth=1)
        ax.errorbar(pos, means, yerr=stds, fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
    ax.set_xticks(x, [f"FPR ≤ {f:.0%}" for f in fprs])
    ax.set_ylabel("Recall of laundering accounts", color=INK)
    ax.set_ylim(0, 1.05)
    ax.set_title("Recall at fixed alert budgets (mean ± sd over seeds)", color=INK, fontsize=11, loc="left", pad=26)
    _style(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, ncol=len(models), loc="lower left", bbox_to_anchor=(0, 1.0),
              handlelength=1.2, columnspacing=1.0, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fig_typology(typ: pd.DataFrame, path: Path) -> None:
    models = [m for m in MAIN if m in typ.index]
    data = typ.loc[models]
    fig, ax = plt.subplots(figsize=(8.0, 3.4), dpi=150)
    im = ax.imshow(data.to_numpy(), cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#f4f9ff", "#9dc8f7", "#257de0", "#0e3d7e"]), vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(models)), [LABELS[m] for m in models], fontsize=9, color=INK)
    ax.set_xticks(range(data.shape[1]), [c.replace("_", " ") for c in data.columns], rotation=30, ha="right",
                  fontsize=9, color=INK)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.55 else INK)
    ax.set_title("Recall at 1% FPR by laundering typology", color=INK, fontsize=11, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fig_importance(importance: dict[str, float], path: Path) -> None:
    imp = pd.Series(importance).sort_values().tail(15)
    imp = imp / imp.sum()
    colors = [PALETTE["xgb_graph"] if k.startswith("g_") else PALETTE["xgb_tabular"] for k in imp.index]
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    ax.barh(range(len(imp)), imp.to_numpy(), color=colors, height=0.7)
    ax.set_yticks(range(len(imp)), [k.removeprefix("g_") for k in imp.index], fontsize=8, color=INK)
    ax.set_xlabel("Share of total gain (top 15)", color=INK)
    ax.set_title("XGBoost (tabular + graph): what the trees split on", color=INK, fontsize=11, loc="left")
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=PALETTE["xgb_graph"], label="graph feature"),
                       Patch(color=PALETTE["xgb_tabular"], label="tabular feature")],
              frameon=False, fontsize=8, loc="lower right")
    _style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fig_training(history: dict[str, list[dict]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    for name, hist in history.items():
        if name not in PALETTE:
            continue
        h = pd.DataFrame(hist)
        ax.plot(h["epoch"], h["val_ap"], color=PALETTE[name], linewidth=1.6, label=LABELS[name])
    ax.set_xlabel("Epoch", color=INK)
    ax.set_ylabel("Validation PR-AUC", color=INK)
    ax.set_title("GNN training curves (seed 0, early stopping on val PR-AUC)", color=INK, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _fmt(summary: dict, m: str, key: str) -> str:
    v = summary[m][key]
    return f"{v['mean']:.3f} ± {v['std']:.3f}"


def rebuild_report(run_dir: str | Path) -> Path:
    """Re-render report.md and figures from a finished run's saved artifacts (no retraining)."""
    import json

    run_dir = Path(run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    frame = pd.read_parquet(run_dir / "scores.parquet")
    scores = {c.removeprefix("score_"): frame[c].to_numpy() for c in frame.columns if c.startswith("score_")}
    split = NodeSplit(*(np.flatnonzero(frame["split"].to_numpy() == s) for s in ("train", "val", "test")))
    return write_report(metrics, scores, frame["label"].to_numpy(), split, run_dir)


def write_report(metrics: dict, scores: dict[str, np.ndarray], y: np.ndarray, split: NodeSplit, run_dir: Path) -> Path:
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary = metrics["summary"]
    fprs = metrics["config"]["eval"]["fpr_targets"]
    ks = metrics["config"]["eval"]["precision_at_k"]
    typ = pd.DataFrame(metrics["recall_by_typology@fpr0.01"]).T
    deg = pd.DataFrame(metrics["recall_by_degree@fpr0.01"]).T

    _fig_pr(scores, y, split, fig_dir / "pr_curves.png")
    _fig_recall_at_fpr(summary, fprs, fig_dir / "recall_at_fpr.png")
    _fig_typology(typ, fig_dir / "recall_by_typology.png")
    _fig_importance(metrics["xgb_graph_importance"], fig_dir / "xgb_graph_importance.png")
    _fig_training(metrics["gnn_history_seed0"], fig_dir / "gnn_training.png")

    ds = metrics["dataset"]
    n_seeds = len(metrics["config"]["eval"]["seeds"])
    lines = [
        f"# Benchmark report: `{metrics['config']['name']}`",
        "",
        f"Data source: **{metrics['config']['data']['source']}** · "
        f"{ds['n_transactions']:,} transactions · {ds['n_accounts']:,} accounts · {ds['n_banks']} banks · "
        f"{ds['span_days']:.0f} days · laundering accounts {ds['laundering_account_rate']:.2%} · "
        f"laundering transactions {ds['laundering_tx_rate']:.2%}",
        "",
        f"Collapsed graph: {metrics['graph']['nodes']:,} nodes, {metrics['graph']['edges']:,} directed edges. "
        f"Split: `{metrics['config']['split']['strategy']}` "
        f"{metrics['config']['split']['train_frac']:.0%}/{metrics['config']['split']['val_frac']:.0%}/"
        f"{1 - metrics['config']['split']['train_frac'] - metrics['config']['split']['val_frac']:.0%}, "
        f"{n_seeds} seeds. All numbers are on held-out test accounts; mean ± sd across seeds.",
        "",
        "## Headline",
        "",
        "| Model | PR-AUC | " + " | ".join(f"Recall @ FPR {f:.0%}" for f in fprs)
        + " | " + " | ".join(f"Precision @ {k}" for k in ks) + " | F1 (val-tuned threshold) | ROC-AUC |",
        "|---" * (4 + len(fprs) + len(ks)) + "|",
    ]
    for m in summary:
        row = [LABELS.get(m, m), _fmt(summary, m, "pr_auc")]
        row += [_fmt(summary, m, f"recall@fpr{f:g}") for f in fprs]
        row += [_fmt(summary, m, f"precision@{k}") for k in ks]
        row += [_fmt(summary, m, "f1"), _fmt(summary, m, "roc_auc")]
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## Statistical comparison (seed 0 test set, paired bootstrap of PR-AUC difference)", "",
              "| Comparison | Δ PR-AUC | 95% CI | one-sided p |", "|---|---|---|---|"]
    for name, c in metrics["paired_comparisons_seed0"].items():
        a, b = name.split("_vs_")
        lines.append(f"| {LABELS.get(a, a)} vs {LABELS.get(b, b)} | {c['delta_mean']:+.3f} | "
                     f"[{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] | {c['p_value_one_sided']:.3f} |")

    lines += ["", "## Recall at 1% FPR by typology", "", "| Model | " + " | ".join(typ.columns) + " |",
              "|---" * (len(typ.columns) + 1) + "|"]
    for m, row in typ.iterrows():
        lines.append(f"| {LABELS.get(m, m)} | " + " | ".join(f"{v:.2f}" for v in row) + " |")

    lines += ["", "## Recall at 1% FPR by account degree (cold-start analysis)", "",
              "| Model | " + " | ".join(f"degree {c}" for c in deg.columns) + " |", "|---" * (len(deg.columns) + 1) + "|"]
    for m, row in deg.iterrows():
        lines.append(f"| {LABELS.get(m, m)} | " + " | ".join(f"{v:.2f}" for v in row) + " |")

    lines += ["", "## Runtime (seconds, mean per seed)", "", "| Stage / model | Seconds |", "|---|---|"]
    for k, v in metrics["timings"].items():
        lines.append(f"| {LABELS.get(k, k)} | {v:.1f} |")

    lines += ["", "## Figures", ""]
    for f in ("pr_curves", "recall_at_fpr", "recall_by_typology", "xgb_graph_importance", "gnn_training"):
        lines.append(f"![{f}](figures/{f}.png)")
    path = run_dir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
