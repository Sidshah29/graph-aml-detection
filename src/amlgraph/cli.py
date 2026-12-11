"""Command-line interface.

    amlgraph simulate     --config configs/default.yaml        # data only
    amlgraph prepare      --config configs/default.yaml        # data + graph + features
    amlgraph benchmark    --config configs/default.yaml        # full model comparison + report
    amlgraph explain      --run artifacts/sim-20k --account 123
    amlgraph top          --run artifacts/sim-20k --model gnn_gat -n 20
    amlgraph report       --run artifacts/sim-20k
    amlgraph export-neo4j --run artifacts/sim-20k
    amlgraph download-ibm --dest data/raw

Every command accepts ``--set key.path=value`` overrides on top of the YAML config.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from amlgraph.config import load_config
from amlgraph.utils import setup_logging

logger = logging.getLogger("amlgraph")


def _config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", "-c", default="configs/default.yaml", help="YAML run config")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. --set gnn.hidden_dim=128 (repeatable)")
    p.add_argument("--no-cache", action="store_true", help="recompute data and features")


def cmd_simulate(args: argparse.Namespace) -> None:
    from amlgraph.data import load_dataset, save_dataset

    cfg = load_config(args.config, args.overrides)
    data = load_dataset(cfg.data, seed=cfg.seed)
    save_dataset(data, cfg.run_dir / "data")
    print(json.dumps(data.summary(), indent=2))


def cmd_prepare(args: argparse.Namespace) -> None:
    from amlgraph.pipeline import prepare

    cfg = load_config(args.config, args.overrides)
    prep = prepare(cfg, reuse=not args.no_cache)
    print(json.dumps({**prep.data.summary(), "graph_edges": prep.graph.n_edges,
                      "tabular_features": prep.tabular.shape[1],
                      "structural_features": prep.structural.shape[1]}, indent=2))


def cmd_benchmark(args: argparse.Namespace) -> None:
    from amlgraph.evaluation.benchmark import run_benchmark

    cfg = load_config(args.config, args.overrides)
    metrics = run_benchmark(cfg, reuse=not args.no_cache, ablations=not args.no_ablations)
    print((cfg.run_dir / "report.md").read_text(encoding="utf-8"))
    best = max(metrics["summary"], key=lambda m: metrics["summary"][m]["pr_auc"]["mean"])
    logger.info("Best model by PR-AUC: %s", best)


def cmd_report(args: argparse.Namespace) -> None:
    from amlgraph.evaluation.report import rebuild_report

    print(rebuild_report(args.run))


def cmd_explain(args: argparse.Namespace) -> None:
    from amlgraph.explain import build_case

    case = build_case(args.run, args.account, args.model)
    if args.json:
        print(case.to_json())
        return
    print(f"\nCASE FILE  account {case.account_id} (index {case.account})  ground truth: {case.label}\n")
    print("Scores:   " + "  ".join(f"{k}={v:.3f} (#{case.rank[k]})" for k, v in case.scores.items()))
    print("Rules:    " + (", ".join(case.rules_fired) or "none"))
    print("Drivers:")
    for d in case.top_drivers:
        print(f"  {d['contribution']:+.3f}  {d['feature']:<34} = {d['value']:.3f}   ({d['meaning']})")
    print(f"Evidence subgraph: {len(case.subgraph_nodes)} accounts, {len(case.subgraph_edges)} transactions")
    print("\n" + case.narrative + "\n")


def cmd_top(args: argparse.Namespace) -> None:
    import pandas as pd

    scores = pd.read_parquet(Path(args.run) / "scores.parquet")
    col = f"score_{args.model}"
    view = scores.loc[scores["split"] == args.split] if args.split != "all" else scores
    top = view.nlargest(args.n, col)[["account", col, "label", "split"]]
    print(top.to_string(index=False))
    print(f"\nprecision of this list: {top['label'].mean():.2%}")


def cmd_export(args: argparse.Namespace) -> None:
    from amlgraph.export.neo4j import export_csv, load_bolt

    if args.uri:
        load_bolt(args.run, args.uri, args.user, args.password)
    else:
        print(export_csv(args.run, args.out))


def cmd_download(args: argparse.Namespace) -> None:
    from amlgraph.data import ibm

    for f in args.files:
        print(ibm.download(args.dest, f))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="amlgraph", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("simulate", help="generate (or load) the dataset only")
    _config_args(p)
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("prepare", help="dataset + graph + features (cached)")
    _config_args(p)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("benchmark", help="train and compare every model, write report")
    _config_args(p)
    p.add_argument("--no-ablations", action="store_true")
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("report", help="re-render report.md and figures of a finished run")
    p.add_argument("--run", required=True)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("explain", help="case file for one account")
    p.add_argument("--run", required=True)
    p.add_argument("--account", type=int, required=True)
    p.add_argument("--model", default="gnn_gat")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_explain)

    p = sub.add_parser("top", help="highest-scored accounts (the alert queue)")
    p.add_argument("--run", required=True)
    p.add_argument("--model", default="gnn_gat")
    p.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    p.add_argument("-n", type=int, default=20)
    p.set_defaults(func=cmd_top)

    p = sub.add_parser("export-neo4j", help="write neo4j-admin import CSVs (or load over bolt)")
    p.add_argument("--run", required=True)
    p.add_argument("--out")
    p.add_argument("--uri")
    p.add_argument("--user", default="neo4j")
    p.add_argument("--password", default="")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("download-ibm", help="download IBM AMLworld files via the Kaggle CLI")
    p.add_argument("--dest", default="data/raw")
    p.add_argument("--files", nargs="+", default=["HI-Small_Trans.csv", "HI-Small_Patterns.txt"])
    p.set_defaults(func=cmd_download)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    setup_logging(args.log_level)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
