"""Full pipeline on a tiny world: benchmark -> report -> case file -> neo4j export -> CLI."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from amlgraph.cli import main
from amlgraph.config import load_config
from amlgraph.evaluation.benchmark import run_benchmark
from amlgraph.explain import build_case
from amlgraph.export.neo4j import export_csv


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("runs")
    cfg = load_config("configs/smoke.yaml", [f"output_dir={out.as_posix()}", "eval.seeds=[0]",
                                              "data.simulator.n_accounts=600", "gnn.epochs=8"])
    metrics = run_benchmark(cfg, reuse=False, ablations=False)
    return cfg, metrics


def test_benchmark_outputs(run):
    cfg, metrics = run
    d = cfg.run_dir
    for f in ("metrics.json", "report.md", "scores.parquet", "results_summary.csv", "figures/pr_curves.png"):
        assert (d / f).exists(), f
    assert set(metrics["summary"]) == {"rules", "xgb_tabular", "xgb_graph", "gnn_sage", "gnn_gat"}
    scores = pd.read_parquet(d / "scores.parquet")
    assert scores.filter(like="score_").apply(lambda c: c.between(0, 10).all()).all()
    for realised in metrics["recall_at_fpr_check"].values():
        assert realised <= 0.01


def test_case_file_and_export(run):
    cfg, _ = run
    scores = pd.read_parquet(cfg.run_dir / "scores.parquet")
    acct = int(scores.loc[scores["label"] == 1, "account"].iloc[0])
    case = build_case(cfg.run_dir, acct)
    assert case.account == acct and case.subgraph_nodes[0]["focal"]
    assert case.narrative and json.loads(case.to_json())["account"] == acct
    out = export_csv(cfg.run_dir)
    nodes = pd.read_csv(out / "accounts.csv")
    assert "score_gnn_sage:float" in nodes.columns


def test_config_rejects_unknown_keys():
    with pytest.raises(KeyError):
        load_config(None, ["gnn.hiden_dim=3"])


def test_cli_top(run, capsys):
    cfg, _ = run
    assert main(["top", "--run", str(cfg.run_dir), "-n", "5"]) == 0
    assert "precision of this list" in capsys.readouterr().out
