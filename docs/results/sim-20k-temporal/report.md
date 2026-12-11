# Benchmark report: `sim-20k-temporal`

Data source: **simulator** · 502,293 transactions · 20,000 accounts · 60 banks · 60 days · laundering accounts 5.62% · laundering transactions 0.47%

Collapsed graph: 20,000 nodes, 247,158 directed edges. Split: `temporal` 60%/20%/20%, 3 seeds. All numbers are on held-out test accounts; mean ± sd across seeds.

## Headline

| Model | PR-AUC | Recall @ FPR 1% | Recall @ FPR 5% | Recall @ FPR 10% | Precision @ 100 | Precision @ 250 | F1 (val-tuned threshold) | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Rule engine | 0.218 ± 0.002 | 0.103 ± 0.002 | 0.340 ± 0.001 | 0.340 ± 0.001 | 0.440 ± 0.000 | 0.399 ± 0.002 | 0.362 ± 0.001 | 0.628 ± 0.001 |
| XGBoost · tabular | 0.776 ± 0.008 | 0.545 ± 0.017 | 0.754 ± 0.020 | 0.866 ± 0.021 | 0.983 ± 0.006 | 0.769 ± 0.005 | 0.656 ± 0.022 | 0.962 ± 0.003 |
| XGBoost · tabular + graph | 0.776 ± 0.030 | 0.547 ± 0.021 | 0.755 ± 0.034 | 0.887 ± 0.051 | 0.990 ± 0.010 | 0.769 ± 0.029 | 0.644 ± 0.025 | 0.965 ± 0.007 |
| DirSAGE | 0.949 ± 0.004 | 0.871 ± 0.020 | 0.957 ± 0.004 | 0.979 ± 0.002 | 1.000 ± 0.000 | 0.979 ± 0.002 | 0.876 ± 0.013 | 0.991 ± 0.001 |
| DirGAT | 0.989 ± 0.004 | 0.976 ± 0.007 | 0.993 ± 0.004 | 0.997 ± 0.000 | 1.000 ± 0.000 | 0.997 ± 0.002 | 0.957 ± 0.015 | 0.999 ± 0.000 |

## Statistical comparison (seed 0 test set, paired bootstrap of PR-AUC difference)

| Comparison | Δ PR-AUC | 95% CI | one-sided p |
|---|---|---|---|
| DirGAT vs XGBoost · tabular + graph | +0.201 | [+0.164, +0.236] | 0.000 |
| DirGAT vs XGBoost · tabular | +0.215 | [+0.176, +0.254] | 0.000 |
| DirGAT vs Rule engine | +0.775 | [+0.731, +0.815] | 0.000 |

## Recall at 1% FPR by typology

| Model | bipartite | cycle | fan_in | fan_out | gather_scatter | layering_chain | scatter_gather | stack |
|---|---|---|---|---|---|---|---|---|
| Rule engine | 0.08 | 0.16 | 0.17 | 0.08 | 0.18 | 0.17 | 0.19 | 0.21 |
| XGBoost · tabular | 0.73 | 0.79 | 0.61 | 0.67 | 0.67 | 0.80 | 0.83 | 0.67 |
| XGBoost · tabular + graph | 0.75 | 0.78 | 0.62 | 0.64 | 0.66 | 0.79 | 0.84 | 0.70 |
| DirSAGE | 0.92 | 0.99 | 0.82 | 0.89 | 0.92 | 0.96 | 0.98 | 0.95 |
| DirGAT | 0.99 | 1.00 | 0.96 | 0.97 | 1.00 | 1.00 | 0.99 | 0.97 |

## Recall at 1% FPR by account degree (cold-start analysis)

| Model | degree 1-5 | degree 6-15 | degree 16-40 | degree 41+ |
|---|---|---|---|---|
| Rule engine | 0.03 | 0.05 | 0.21 | 0.82 |
| XGBoost · tabular | 0.22 | 0.61 | 0.76 | 0.77 |
| XGBoost · tabular + graph | 0.21 | 0.59 | 0.80 | 0.71 |
| DirSAGE | 1.00 | 0.79 | 0.87 | 0.77 |
| DirGAT | 1.00 | 0.95 | 0.99 | 0.93 |

## Runtime (seconds, mean per seed)

| Stage / model | Seconds |
|---|---|
| data | 5.7 |
| graph | 2.0 |
| tabular_features | 10.7 |
| structural_features | 64.7 |
| Rule engine | 0.3 |
| XGBoost · tabular | 9.0 |
| XGBoost · tabular + graph | 13.8 |
| DirSAGE | 100.8 |
| DirGAT | 328.0 |

## Figures

![pr_curves](figures/pr_curves.png)
![recall_at_fpr](figures/recall_at_fpr.png)
![recall_by_typology](figures/recall_by_typology.png)
![xgb_graph_importance](figures/xgb_graph_importance.png)
![gnn_training](figures/gnn_training.png)
