# Results

All numbers below are produced by the commands in [REPRODUCING.md](REPRODUCING.md). The raw outputs
(per-seed CSVs, `metrics.json` with the fully resolved config, figures) are committed under
[`docs/results/`](results/). Protocol details are in [METHODOLOGY.md](METHODOLOGY.md).

## Setup

| | |
|---|---|
| Data | simulator, seed 7: 502,293 transactions, 20,000 accounts, 60 banks, 14 currencies, 60 days |
| Laundering | 220 schemes over 8 typologies, 2,338 laundering transactions (0.47%), 1,124 laundering accounts (5.62%) |
| Graph | 247,158 directed account-pair edges, each with 11 attributes |
| Split | stratified 60/20/20 over active accounts (12,000 / 4,000 / 4,000), 3 seeds |
| Hardware | 4-core laptop CPU, no GPU; full run takes 33 minutes |

## 1. Main comparison

Test accounts, mean ± sd over 3 seeds.

| Model | PR-AUC | Recall @1% FPR | Recall @5% FPR | Recall @10% FPR | Precision @100 | Precision @250 | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Rule engine | 0.196 ± 0.024 | 0.081 ± 0.035 | 0.212 ± 0.020 | 0.404 ± 0.027 | 0.330 ± 0.035 | 0.297 ± 0.027 | 0.340 ± 0.019 | 0.664 ± 0.020 |
| XGBoost (tabular) | 0.848 ± 0.028 | 0.717 ± 0.043 | 0.883 ± 0.021 | 0.942 ± 0.016 | 0.973 ± 0.031 | 0.709 ± 0.027 | 0.760 ± 0.020 | 0.979 ± 0.003 |
| XGBoost (tabular + graph) | 0.850 ± 0.019 | 0.720 ± 0.020 | 0.884 ± 0.016 | 0.942 ± 0.013 | 0.980 ± 0.026 | 0.709 ± 0.024 | 0.750 ± 0.019 | 0.979 ± 0.005 |
| DirSAGE | 0.911 ± 0.009 | 0.850 ± 0.036 | 0.927 ± 0.022 | 0.957 ± 0.009 | 0.997 ± 0.006 | 0.773 ± 0.022 | 0.846 ± 0.013 | 0.984 ± 0.005 |
| **DirGAT** | **0.978 ± 0.004** | **0.967 ± 0.007** | **0.991 ± 0.004** | **0.997 ± 0.003** | **1.000 ± 0.000** | **0.867 ± 0.005** | **0.922 ± 0.016** | **0.997 ± 0.002** |

Precision @250 is capped at 0.90, because each test fold contains 225 positives.

**Significance (seed 0, paired bootstrap, 1,000 resamples of the same test accounts):**

| Comparison | Δ PR-AUC | 95% CI | one-sided p |
|---|---|---|---|
| DirGAT vs XGBoost (tabular + graph) | +0.112 | [+0.079, +0.145] | < 0.001 |
| DirGAT vs XGBoost (tabular) | +0.103 | [+0.073, +0.136] | < 0.001 |
| DirGAT vs rule engine | +0.768 | [+0.716, +0.817] | < 0.001 |

![recall at fpr](results/sim-20k/figures/recall_at_fpr.png)
![pr curves](results/sim-20k/figures/pr_curves.png)

**Reading the table.**

1. **The rule engine is where the industry's false-positive problem comes from.** At a 10% FPR it
   finds only 40% of laundering accounts. Its top-100 alerts are 67% false. Its scenarios fire on
   payroll (fan-out), merchants (fan-in) and large legitimate purchases as readily as on laundering.
2. **Tabular ML is a strong baseline**, and any GNN claim has to clear it. It reaches 0.85 PR-AUC
   because mules that receive amounts far above their usual scale stand out
   (`out_usd_max` and `in_usd_max` alone account for 61% of the top-15 split gain; see the importance figure below).
3. **Adding 20 hand-engineered graph features to XGBoost changes almost nothing** (+0.002 PR-AUC,
   within noise). Global or 2-hop structural statistics are dominated by legitimate structure:
   merchants have extreme in-degree, payroll accounts have extreme 2-path multiplicity, and social
   circles have reciprocity and triangles.
4. **Learned message passing adds 6-13 PR-AUC points.** The gain is largest exactly where analysts
   need it: recall at a 1% FPR rises from 0.72 to 0.97.

![feature importance](results/sim-20k/figures/xgb_graph_importance.png)

## 2. Ablations: what the GNN gain is made of

| Variant | PR-AUC | Recall @1% FPR | Δ PR-AUC vs DirSAGE |
|---|---|---|---|
| DirSAGE (full) | 0.911 ± 0.009 | 0.850 ± 0.036 | |
| without reverse (out-neighbour) messages | 0.874 ± 0.007 | 0.766 ± 0.016 | −0.037 |
| without edge attributes | 0.870 ± 0.014 | 0.766 ± 0.048 | −0.041 |
| DirGAT (attention over edge-attributed messages) | 0.978 ± 0.004 | 0.967 ± 0.007 | +0.067 |

Both design choices carry real signal. A standard forward-only message-passing network (the
default in GraphSAGE and GAT implementations) gives up about 40% of the gain over XGBoost. So does
ignoring what the edges carry. Attention makes the largest single difference. The next section
shows why.

![training curves](results/sim-20k/figures/gnn_training.png)

## 3. Where the attention goes

Most laundering accounts (90%) keep their normal activity. A typical mule has 20-30 ordinary
transactions and 1-3 laundering ones. Aggregation dilutes those few edges; attention can pick them
out. [`scripts/attention_analysis.py`](../scripts/attention_analysis.py) retrains DirGAT on the
seed-0 split and inspects first-layer attention for every **test** laundering account that has both
laundering and legitimate edges in a channel. The model never sees edge labels.

| | incoming channel | outgoing channel |
|---|---|---|
| test laundering accounts with mixed edges | 132 | 142 |
| share of those edges that are laundering (uniform-attention baseline) | 31.5% | 21.7% |
| share of attention placed on laundering edges | **59.0%** | **56.0%** |
| median lift over uniform | **2.2×** | **3.3×** |
| accounts where attention on laundering edges exceeds uniform | **100%** | **100%** |

Without supervision on edges, the model learned to locate the laundering transfers inside
camouflaged accounts. This explains the gain, and it makes the alerts explainable: the
highest-attention edges of a flagged account are the transactions to show an investigator.

## 4. Breakdown by typology and by account degree

Recall at 1% FPR (threshold set on all test negatives), mean over 3 seeds.

| Model | bipartite | cycle | fan-in | fan-out | gather-scatter | layering chain | scatter-gather | stack |
|---|---|---|---|---|---|---|---|---|
| Rule engine | 0.18 | 0.14 | 0.12 | 0.12 | 0.10 | 0.17 | 0.12 | 0.13 |
| XGBoost (tabular) | 0.79 | 0.96 | 0.77 | 0.72 | 0.73 | 0.83 | 0.91 | 0.82 |
| XGBoost (tabular + graph) | 0.81 | 0.98 | 0.77 | 0.74 | 0.71 | 0.88 | 0.89 | 0.84 |
| DirSAGE | 0.94 | 0.97 | 0.87 | 0.85 | 0.85 | 0.95 | 0.97 | 0.92 |
| DirGAT | 0.99 | 0.99 | 0.96 | 0.96 | 0.98 | 0.99 | 0.99 | 0.99 |

The biggest gains are on the *broadcast* typologies: fan-in, fan-out, gather-scatter and bipartite.
In these, each mule handles a single moderate transfer, which is nearly invisible in its own
aggregates. Cycles are already easy for XGBoost, because every member both receives and forwards
similar amounts, which pass-through features capture.

![typology](results/sim-20k/figures/recall_by_typology.png)

| Model | degree 1-5 | degree 6-15 | degree 16-40 | degree 41+ |
|---|---|---|---|---|
| *test positives (seed 0)* | *29* | *71* | *108* | *17* |
| Rule engine | 0.00 | 0.03 | 0.12 | 0.16 |
| XGBoost (tabular) | 0.92 | 0.57 | 0.79 | 0.74 |
| XGBoost (tabular + graph) | 0.93 | 0.57 | 0.80 | 0.68 |
| DirSAGE | 0.98 | 0.79 | 0.87 | 0.84 |
| DirGAT | 1.00 | 0.97 | 0.97 | 0.92 |

**Cold-start question (raised in ARCHITECTURE.md).** Low-degree accounts are *not* where GNNs
struggle here. Dedicated shells (degree 1-5) are easy for every learned model, because their whole
history is laundering. The hard band is 6-15 counterparties: real but thin histories with a little
laundering mixed in. There, DirGAT lifts recall from 0.57 to 0.97.

## 5. Temporal split

Same world, but accounts are ordered by when they first transact. The earliest 60% are used for
training and the latest 20% for testing
([report](results/sim-20k-temporal/report.md)). This is closer to deployment: the model must score
accounts that appeared after it was trained. Two differences from the stratified split matter:

- **Test prevalence is higher** (7.9% vs 5.6%), because dedicated shells tend to appear late.
  Raw PR-AUC values are therefore not directly comparable to section 1. Compare models *within*
  this table.
- **The split is deterministic**, so the 3 seeds vary only model initialisation. The ± values are
  correspondingly small.

| Model | PR-AUC | Recall @1% FPR | Recall @5% FPR | Precision @100 | F1 |
|---|---|---|---|---|---|
| Rule engine | 0.218 ± 0.002 | 0.103 ± 0.002 | 0.340 ± 0.001 | 0.440 ± 0.000 | 0.362 ± 0.001 |
| XGBoost (tabular) | 0.776 ± 0.008 | 0.545 ± 0.017 | 0.754 ± 0.020 | 0.983 ± 0.006 | 0.656 ± 0.022 |
| XGBoost (tabular + graph) | 0.776 ± 0.030 | 0.547 ± 0.021 | 0.755 ± 0.034 | 0.990 ± 0.010 | 0.644 ± 0.025 |
| DirSAGE | 0.949 ± 0.004 | 0.871 ± 0.020 | 0.957 ± 0.004 | 1.000 ± 0.000 | 0.876 ± 0.013 |
| **DirGAT** | **0.989 ± 0.004** | **0.976 ± 0.007** | **0.993 ± 0.004** | **1.000 ± 0.000** | **0.957 ± 0.015** |

Paired bootstrap, seed 0: DirGAT vs XGBoost (tabular + graph) Δ PR-AUC **+0.201** [+0.164, +0.236].

**The gap roughly doubles under distribution shift.** XGBoost's recall at 1% FPR drops from 0.72
to 0.55, while both GNNs hold or improve. The degree breakdown shows why:

| Recall @1% FPR | degree 1-5 | degree 6-15 | degree 16-40 | degree 41+ |
|---|---|---|---|---|
| *test positives (seed 0)* | *89* | *132* | *90* | *5* |
| XGBoost (tabular) | 0.22 | 0.61 | 0.76 | 0.77 |
| XGBoost (tabular + graph) | 0.21 | 0.59 | 0.80 | 0.71 |
| DirSAGE | 1.00 | 0.79 | 0.87 | 0.77 |
| DirGAT | 1.00 | 0.95 | 0.99 | 0.93 |

New, thinly-connected accounts are the real cold-start case. The tabular model has almost nothing
to go on: a handful of transactions and a short activity span, unlike anything in its training
distribution. The GNNs score these accounts by *whom they transact with*, and catch all 89.
(The 41+ column has only 5 positives and should not be over-read.)
This answers the cold-start question in ARCHITECTURE.md the opposite way from the original worry:
for new accounts, graph context is the most reliable signal available, not the least.

## 6. Robustness sweep

How do the conclusions depend on the simulator's difficulty knobs? Each knob is varied in turn,
with everything else at its default (blend-in 0.5, structuring 0.45, mule reuse 0.55). Each run uses
a smaller world (8,000 accounts, 88 schemes), 2 seeds, and DirSAGE only, because DirGAT is too
slow for a 9-world sweep on CPU. Raw data: [`results/robustness.csv`](results/robustness.csv).

![robustness](results/robustness.png)

| Knob | Value | Rules | XGB tabular | XGB + graph | DirSAGE | DirSAGE − best XGB |
|---|---|---|---|---|---|---|
| blend-in | 0.0 | 0.115 | 0.841 | 0.842 | **0.891** | +0.049 |
| | 0.5 | 0.172 | 0.800 | 0.807 | **0.826** | +0.019 |
| | 1.0 | 0.292 | 0.847 | 0.848 | **0.868** | +0.020 |
| structuring share | 0.00 | 0.152 | 0.693 | 0.715 | **0.793** | +0.078 |
| | 0.45 | 0.172 | 0.800 | 0.807 | **0.826** | +0.019 |
| | 0.90 | 0.238 | 0.901 | **0.911** | 0.886 | −0.025 |
| mule reuse | 0.00 | 0.186 | **0.862** | 0.855 | 0.855 | −0.007 |
| | 0.55 | 0.172 | 0.800 | 0.807 | **0.826** | +0.019 |
| | 0.90 | 0.193 | 0.751 | 0.752 | **0.846** | +0.094 |

What the sweep says, including where the GNN does *not* win:

- **The graph model's advantage depends on the threat.** It is largest when laundering leaves no
  amount-level trace (no structuring: +0.078) and when mule networks are densely reused (+0.094).
  These are the regimes that sophisticated, professionally organised laundering pushes towards.
- **When most schemes structure their amounts, XGBoost is as good or better** (−0.025 at 90%
  structuring). Near-threshold counts are a strong per-account signal, and trees use them
  directly. With isolated one-off schemes (mule reuse 0) the two are tied. A production system
  should therefore *ensemble* the two, not replace one with the other.
- **XGBoost degrades as mule reuse grows** (0.862 → 0.751). DirSAGE does not (0.855 → 0.846),
  because reused mules are exactly what neighbourhood aggregation exploits.
- **The rule engine never exceeds 0.30 PR-AUC** in any setting.
- These are single-world, 2-seed runs at 40% scale. Differences under about 0.02 are within noise
  (compare the 3-seed spreads in section 1).

## 7. Runtime (4-core CPU, mean per seed)

| Stage | Seconds |
|---|---|
| simulate 500K transactions | 4.8 |
| build graph | 1.7 |
| 54 tabular features | 10.1 |
| 20 structural features (incl. sampled betweenness) | 58.0 |
| rule engine | 0.3 |
| XGBoost tabular / + graph | 7.0 / 11.4 |
| DirSAGE (≈130 epochs, early stopped) | 92.5 |
| DirGAT (≈140 epochs, early stopped) | 355.7 |

## 8. Caveats

- **Synthetic data, single world draw.** The simulator encodes typologies and confounders from the
  AML literature, but it is not calibrated against any bank's data. The *ordering* of methods, and
  the mechanism behind it (sections 2 and 3), are the transferable findings, not the absolute values.
  `configs/ibm_hi_small.yaml` runs the identical pipeline on IBM AMLworld.
- **Transductive setting.** Test accounts' edges are visible during training (their labels are
  not), under both splits. Section 5 adds distribution shift, but it is not a fully inductive,
  streaming evaluation.
- **Label definition.** Every endpoint of a laundering transaction is positive, including one-hop
  recipients at the end of chains. This is the usual node-level convention on AMLworld, but it is
  generous compared with "originator" labels.
- **DirGAT's scores saturate near 1.0** for many positives. Rankings stay well defined, but
  probabilities are not calibrated. Use isotonic or Platt calibration on the validation split before
  thresholding in production.
