# Graph-Based AML Transaction Monitoring

> Detecting money-laundering networks with direction-aware graph neural networks, benchmarked
> against a rule engine and tabular XGBoost at fixed alert budgets.

[![ci](https://github.com/Sidshah29/graph-aml-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Sidshah29/graph-aml-detection/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Rule-based transaction monitoring generates mostly false alerts, and tabular ML scores each account
in isolation. Laundering, though, is a *network* phenomenon: structuring, layering and mule
recruitment show up in who pays whom, in which direction and in what order. This repository is a
complete, reproducible pipeline that tests that claim. It covers data, the transaction graph,
features, three generations of detectors, an evaluation harness built around analyst capacity, and
investigator tooling.

## Headline result

Simulated world of 20,000 accounts, 502,293 transactions over 60 days, eight laundering typologies,
5.6% of accounts involved. Scores are on held-out accounts, mean ± sd over 3 seeds
([full report](docs/results/sim-20k/report.md)).

| Detector | PR-AUC | Recall @ 1% FPR | Recall @ 5% FPR | Precision @ top-100 |
|---|---|---|---|---|
| Rule engine (7 scenarios) | 0.196 ± 0.024 | 0.081 ± 0.035 | 0.212 ± 0.020 | 0.330 ± 0.035 |
| XGBoost, 54 tabular features | 0.848 ± 0.028 | 0.717 ± 0.043 | 0.883 ± 0.021 | 0.973 ± 0.031 |
| XGBoost, + 20 graph features | 0.850 ± 0.019 | 0.720 ± 0.020 | 0.884 ± 0.016 | 0.980 ± 0.026 |
| **DirSAGE** (this repo) | 0.911 ± 0.009 | 0.850 ± 0.036 | 0.927 ± 0.022 | 0.997 ± 0.006 |
| **DirGAT** (this repo) | **0.978 ± 0.004** | **0.967 ± 0.007** | **0.991 ± 0.004** | **1.000 ± 0.000** |

- **At a 1% false-positive budget, DirGAT catches 97% of laundering accounts.** XGBoost catches 72%
  and the rule engine 8%. A paired bootstrap of the PR-AUC gain over the strongest baseline gives
  +0.112, 95% CI [+0.079, +0.145].
- **Hand-engineered graph features barely help XGBoost** (+0.002 PR-AUC), even though they include
  PageRank, cycle counts, betweenness and scatter-gather multiplicity. The gain comes from *learned*,
  local, edge-aware message passing, not from adding global centralities to a table.
- **Direction matters.** Removing the reverse (out-neighbour) channel costs DirSAGE 0.037 PR-AUC and
  8 points of recall at 1% FPR. Removing the edge attributes costs about the same.
- **Hard cases improve the most.** For accounts with 6-15 counterparties, recall at 1% FPR goes from
  0.57 (XGBoost) to 0.97 (DirGAT). For fan-out mules it goes from 0.72 to 0.96.
- **The gap widens under a deployment-like temporal split** (train on early accounts, test on new
  ones): PR-AUC is 0.989 vs 0.776 (Δ +0.201, CI [+0.164, +0.236]). On brand-new accounts with at most
  5 counterparties, XGBoost catches 22% and both GNNs catch all 89.
- **The attention is interpretable.** On test mules whose histories mix laundering and normal
  activity, DirGAT puts 2.2-3.3× the uniform share of attention on the laundering transfers, without
  ever seeing edge labels.
- **The win has limits, and they are reported.** In a robustness sweep, XGBoost matches or beats
  DirSAGE when 90% of schemes structure their amounts just under the reporting threshold (a strong
  per-account signal), and when there is no mule reuse. The graph advantage is largest when
  amounts leave no trace and mule networks are densely reused
  ([RESULTS §6](docs/RESULTS.md#6-robustness-sweep)).

<p align="center">
  <img src="docs/results/sim-20k/figures/recall_at_fpr.png" width="49%"/>
  <img src="docs/results/sim-20k/figures/pr_curves.png" width="46%"/>
</p>
<p align="center"><img src="docs/results/sim-20k/figures/recall_by_typology.png" width="80%"/></p>

> **Scope of the claim.** These numbers come from a simulator written for this project (described
> below and in [METHODOLOGY.md](docs/METHODOLOGY.md#22-typology-simulator-amlgraphdatasimulator)).
> They show the *relative* behaviour of methods under controlled conditions, not production
> performance. The identical pipeline runs on IBM's public AMLworld benchmark with one config switch
> ([`configs/ibm_hi_small.yaml`](configs/ibm_hi_small.yaml)).

## What is in the box

```
amlgraph benchmark -c configs/default.yaml        # data -> graph -> features -> 7 models x 3 seeds -> report
```

| Stage | What it does | Where |
|---|---|---|
| **Data** | Canonical validated schema. IBM AMLworld adapter (Kaggle download, bank-qualified ids, USD normalisation, typology parser). Agent-based simulator with legitimate confounders (merchant fan-in, payroll fan-out, reciprocal transfers, B2B wires) and 8 laundering typologies with mule reuse, camouflage, blend-in and partial structuring. | `data/` |
| **Graph** | Multigraph collapsed to an attributed digraph (11 edge summaries per account pair). 20 structural features computed with sparse linear algebra: volume-weighted PageRank in both directions, directed 3/4-cycles, 2-path multiplicity, clustering, k-core, betweenness, neighbour-degree statistics. Tested against networkx. | `graph/` |
| **Tabular features** | 54 per-account features a non-graph system sees: volume, threshold behaviour, channel mix, timing, 48h pass-through ratio. | `features/` |
| **Detectors** | Rule engine. XGBoost (class-weighted, early stopping on PR-AUC, Optuna, TreeSHAP). **DirSAGE / DirGAT**: reverse message passing, volume-weighted CSR aggregation, attention with edge-feature logits, residual + LayerNorm + jumping knowledge. About 300 lines of plain PyTorch with no compiled graph library. | `models/` |
| **Evaluation** | Strict recall at FPR (ties never exceed the budget), precision@k, bootstrap CIs, paired bootstrap tests, per-typology and per-degree recall, stratified or temporal splits, ablations. | `evaluation/` |
| **Investigation** | Case files with scores, fired rules, TreeSHAP drivers, an evidence subgraph and a templated narrative. Streamlit console with an alert queue and analyst-capacity slider. Neo4j bulk-import export with investigative Cypher (cycles, scatter-gather, structuring). | `explain/`, `app/`, `export/` |
| **Engineering** | Typed YAML config (unknown keys fail), `--set` overrides, cached stages, 30 tests including an end-to-end run, GitHub Actions CI running a smoke benchmark on every push. | `tests/`, `.github/` |

## Why direction-aware message passing

A fan-out source and a fan-in collector have the same undirected neighbourhood but opposite roles.
Standard GraphSAGE and GAT aggregate only along edge direction, so a node never sees where its money
*goes*. Every layer here aggregates incoming and outgoing neighbours with separate weights:

```
h'_v = W_self h_v + W_in · AGG_{u→v}(h_u, e_uv) + W_out · AGG_{v→w}(h_w, e_vw)
```

In DirSAGE, AGG is a volume-weighted mean computed as two sparse-dense products per layer. In
DirGAT, AGG is multi-head additive attention whose logits include the edge's transaction summary.
The attention variant can therefore pick out the few laundering transfers inside an otherwise normal
account history (the "camouflage" case), which per-account aggregates dilute.
[`scripts/attention_analysis.py`](scripts/attention_analysis.py) measures this directly
([results](docs/RESULTS.md#where-the-attention-goes)).

## An example alert

Account `25:000003A1A` is an ordinary individual account: 29 transactions, mostly small card
purchases. It received a single crypto transfer at the end of a layering chain.

```
$ amlgraph explain --run artifacts/sim-20k --account 14874
Scores:   rules=0.000  xgb_tabular=0.009  xgb_graph=0.002  gnn_sage=0.945  gnn_gat=0.999
Rules:    none
...
On its own history the account looks ordinary (feature-based XGBoost score 0.002); the alert is
driven by who it transacts with. No threshold scenario fired. 1 of its 16 direct counterparties and
49 of 1576 accounts within two hops score ≥ 0.5.
```

The rule engine and both XGBoost models score it near zero. The DirSAGE ablation without edge
attributes also misses it (0.006). Both GNNs that see the edge and its sender flag it.

## Quick start

```bash
git clone https://github.com/Sidshah29/graph-aml-detection
cd graph-aml-detection
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,app]"

pytest -p no:warnings                                     # 30 tests, ~1 min
amlgraph benchmark -c configs/smoke.yaml                  # end-to-end in ~1 min
amlgraph benchmark -c configs/default.yaml                # headline run, ~35 min on a 4-core CPU
amlgraph top     --run artifacts/sim-20k -n 25            # the alert queue
amlgraph explain --run artifacts/sim-20k --account 14874  # a case file
streamlit run app/streamlit_app.py -- --run artifacts/sim-20k
```

On IBM AMLworld (requires a Kaggle API token):

```bash
amlgraph download-ibm --dest data/raw
amlgraph benchmark -c configs/ibm_hi_small.yaml
```

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): system design, package layout, key decisions, limitations
- [docs/METHODOLOGY.md](docs/METHODOLOGY.md): data, features, models, evaluation protocol, threats to validity
- [docs/RESULTS.md](docs/RESULTS.md): full results, ablations, temporal split, robustness sweep, attention analysis
- [docs/REPRODUCING.md](docs/REPRODUCING.md): every command behind every number

## Roadmap

- [x] Phase 1: architecture and scaffold
- [x] Phase 2: dataset ingest (IBM adapter and simulator) and graph construction
- [x] Phase 3: rule engine and XGBoost baselines (tabular, and tabular + graph features)
- [x] Phase 4: DirSAGE / DirGAT with reverse message passing and edge attributes
- [x] Phase 5: comparative benchmark harness (multi-seed, CIs, ablations, per-typology, cold-start)
- [x] Phase 6: case files, Streamlit console, Neo4j export
- [ ] Full IBM AMLworld HI-Small run (needs about 16 GB RAM) and LI/HI-Medium with neighbour sampling
- [ ] Temporal GNN (time-respecting message passing) and inductive evaluation on unseen accounts
- [ ] Edge-level (transaction) classification head alongside account scoring
- [ ] Stacked GNN + XGBoost ensemble (the sweep shows they win in different regimes) and score calibration

## References

- Altman et al. *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models.* NeurIPS 2023 Datasets & Benchmarks.
- Egressy et al. *Provably Powerful Graph Neural Networks for Directed Multigraphs.* AAAI 2024.
- Hamilton, Ying, Leskovec. *Inductive Representation Learning on Large Graphs (GraphSAGE).* NeurIPS 2017.
- Veličković et al. *Graph Attention Networks.* ICLR 2018.
- Weber et al. *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks.* KDD Workshop 2019.
- FATF. *Money Laundering and Terrorist Financing Indicators* and typology reports.

## Author

Siddharth Shah · [siddharthgshah.com](https://siddharthgshah.com) · [linkedin.com/in/siddharth29shah](https://linkedin.com/in/siddharth29shah)
