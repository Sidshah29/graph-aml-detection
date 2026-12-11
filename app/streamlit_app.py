"""Investigator console for a benchmark run.

    pip install -e ".[app]"
    streamlit run app/streamlit_app.py -- --run artifacts/sim-20k

Three views:
  1. Benchmark   - the headline comparison and figures from report.md
  2. Alert queue - test-set accounts ranked by any model, with ground truth for evaluation
  3. Case file   - one account: scores, fired rules, TreeSHAP drivers, evidence subgraph, narrative
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

from amlgraph.explain import build_case


def _args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="artifacts/sim-20k")
    return p.parse_args(sys.argv[1:])


@st.cache_data
def load_scores(run: str) -> pd.DataFrame:
    return pd.read_parquet(Path(run) / "scores.parquet")


@st.cache_data
def load_metrics(run: str) -> dict:
    return json.loads((Path(run) / "metrics.json").read_text())


@st.cache_data
def case_for(run: str, account: int, model: str) -> dict:
    return json.loads(build_case(run, account, model).to_json())


def draw_subgraph(case: dict) -> plt.Figure:
    g = nx.MultiDiGraph()
    for n in case["subgraph_nodes"]:
        g.add_node(n["account"], **n)
    for e in case["subgraph_edges"]:
        g.add_edge(e["src"], e["dst"], laundering=e["laundering"])
    pos = nx.spring_layout(nx.DiGraph(g), seed=1, k=0.9)
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=120)
    scores = [g.nodes[n]["score"] for n in g.nodes]
    sizes = [420 if g.nodes[n]["focal"] else 180 for n in g.nodes]
    nx.draw_networkx_nodes(g, pos, node_color=scores, cmap="Blues", vmin=0, vmax=1, node_size=sizes,
                           edgecolors=["#191919" if g.nodes[n]["focal"] else "#999999" for n in g.nodes], ax=ax)
    simple = nx.DiGraph(g)
    nx.draw_networkx_edges(simple, pos, edge_color="#999999", arrows=True, arrowsize=8, width=0.8, ax=ax)
    nx.draw_networkx_labels(g, pos, labels={n: str(n) for n in g.nodes}, font_size=6, ax=ax)
    ax.set_axis_off()
    ax.set_title("Evidence subgraph (node colour = model score, bold ring = focal account)", fontsize=9, loc="left")
    return fig


def main() -> None:
    args = _args()
    st.set_page_config(page_title="Graph AML console", layout="wide")
    run = args.run
    if not (Path(run) / "metrics.json").exists():
        st.error(f"No benchmark run at {run}. Run `amlgraph benchmark -c configs/default.yaml` first.")
        return
    metrics, scores = load_metrics(run), load_scores(run)
    models = [c.removeprefix("score_") for c in scores.columns if c.startswith("score_")]

    st.title("Graph-based AML transaction monitoring")
    ds = metrics["dataset"]
    st.caption(f"{ds['n_transactions']:,} transactions · {ds['n_accounts']:,} accounts · "
               f"{ds['laundering_account_rate']:.1%} laundering accounts · source: {metrics['config']['data']['source']}")
    tab_bench, tab_queue, tab_case = st.tabs(["Benchmark", "Alert queue", "Case file"])

    with tab_bench:
        rows = []
        for m, s in metrics["summary"].items():
            rows.append({"model": m, "PR-AUC": s["pr_auc"]["mean"], "recall@1%FPR": s["recall@fpr0.01"]["mean"],
                         "recall@5%FPR": s["recall@fpr0.05"]["mean"], "precision@100": s["precision@100"]["mean"]})
        st.dataframe(pd.DataFrame(rows).set_index("model").style.format("{:.3f}"), use_container_width=True)
        cols = st.columns(2)
        for i, f in enumerate(["pr_curves", "recall_at_fpr", "recall_by_typology", "xgb_graph_importance"]):
            path = Path(run) / "figures" / f"{f}.png"
            if path.exists():
                cols[i % 2].image(str(path))

    with tab_queue:
        model = st.selectbox("Rank by model", models, index=models.index("gnn_sage") if "gnn_sage" in models else 0)
        budget = st.slider("Analyst capacity (alerts)", 10, 500, 100, step=10)
        test = scores[scores["split"] == "test"].nlargest(budget, f"score_{model}")
        st.metric("Precision of this queue", f"{test['label'].mean():.1%}",
                  help="Share of queued accounts that are truly laundering (test split only).")
        st.dataframe(test[["account", f"score_{model}", "label"]], use_container_width=True, height=420)

    with tab_case:
        default = int(scores.loc[scores["split"] == "test"].nlargest(1, "score_gnn_sage")["account"].iloc[0]) \
            if "score_gnn_sage" in scores else 0
        account = st.number_input("Account index", min_value=0, max_value=len(scores) - 1, value=default)
        case = case_for(run, int(account), "gnn_sage" if "gnn_sage" in models else models[0])
        st.subheader(f"Account {case['account_id']}  (ground truth: {'laundering' if case['label'] else 'clean'})")
        st.write(case["narrative"])
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**Model scores**")
            st.dataframe(pd.DataFrame({"score": case["scores"], "rank": case["rank"]}), use_container_width=True)
            st.markdown("**Scenario rules fired:** " + (", ".join(case["rules_fired"]) or "none"))
            st.markdown("**Top drivers (TreeSHAP, log-odds)**")
            st.dataframe(pd.DataFrame(case["top_drivers"]), use_container_width=True)
        with c2:
            st.pyplot(draw_subgraph(case))
            st.dataframe(pd.DataFrame(case["subgraph_edges"]), use_container_width=True, height=240)


if __name__ == "__main__":
    main()
