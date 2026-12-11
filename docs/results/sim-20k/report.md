# Benchmark report: `sim-20k`

Data source: **simulator** · 502,293 transactions · 20,000 accounts · 60 banks · 60 days · laundering accounts 5.62% · laundering transactions 0.47%

Collapsed graph: 20,000 nodes, 247,158 directed edges. Split: `stratified` 60%/20%/20%, 3 seeds. All numbers are on held-out test accounts; mean ± sd across seeds.

## Headline

| Model | PR-AUC | Recall @ FPR 1% | Recall @ FPR 5% | Recall @ FPR 10% | Precision @ 100 | Precision @ 250 | F1 (val-tuned threshold) | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Rule engine | 0.196 ± 0.024 | 0.081 ± 0.035 | 0.212 ± 0.020 | 0.404 ± 0.027 | 0.330 ± 0.035 | 0.297 ± 0.027 | 0.340 ± 0.019 | 0.664 ± 0.020 |
| XGBoost · tabular | 0.848 ± 0.028 | 0.717 ± 0.043 | 0.883 ± 0.021 | 0.942 ± 0.016 | 0.973 ± 0.031 | 0.709 ± 0.027 | 0.760 ± 0.020 | 0.979 ± 0.003 |
| XGBoost · tabular + graph | 0.850 ± 0.019 | 0.720 ± 0.020 | 0.884 ± 0.016 | 0.942 ± 0.013 | 0.980 ± 0.026 | 0.709 ± 0.024 | 0.750 ± 0.019 | 0.979 ± 0.005 |
| DirSAGE | 0.911 ± 0.009 | 0.850 ± 0.036 | 0.927 ± 0.022 | 0.957 ± 0.009 | 0.997 ± 0.006 | 0.773 ± 0.022 | 0.846 ± 0.013 | 0.984 ± 0.005 |
| DirGAT | 0.978 ± 0.004 | 0.967 ± 0.007 | 0.991 ± 0.004 | 0.997 ± 0.003 | 1.000 ± 0.000 | 0.867 ± 0.005 | 0.922 ± 0.016 | 0.997 ± 0.002 |
| SAGE · forward-only | 0.874 ± 0.007 | 0.766 ± 0.016 | 0.892 ± 0.031 | 0.959 ± 0.014 | 0.987 ± 0.015 | 0.739 ± 0.020 | 0.788 ± 0.010 | 0.980 ± 0.005 |
| SAGE · no edge attrs | 0.870 ± 0.014 | 0.766 ± 0.048 | 0.904 ± 0.011 | 0.951 ± 0.004 | 0.977 ± 0.006 | 0.749 ± 0.019 | 0.784 ± 0.033 | 0.978 ± 0.005 |

## Statistical comparison (seed 0 test set, paired bootstrap of PR-AUC difference)

| Comparison | Δ PR-AUC | 95% CI | one-sided p |
|---|---|---|---|
| DirGAT vs XGBoost · tabular + graph | +0.112 | [+0.079, +0.145] | 0.000 |
| DirGAT vs XGBoost · tabular | +0.103 | [+0.073, +0.136] | 0.000 |
| DirGAT vs Rule engine | +0.768 | [+0.716, +0.817] | 0.000 |

## Recall at 1% FPR by typology

| Model | bipartite | cycle | fan_in | fan_out | gather_scatter | layering_chain | scatter_gather | stack |
|---|---|---|---|---|---|---|---|---|
| Rule engine | 0.18 | 0.14 | 0.12 | 0.12 | 0.10 | 0.17 | 0.12 | 0.13 |
| XGBoost · tabular | 0.79 | 0.96 | 0.77 | 0.72 | 0.73 | 0.83 | 0.91 | 0.82 |
| XGBoost · tabular + graph | 0.81 | 0.98 | 0.77 | 0.74 | 0.71 | 0.88 | 0.89 | 0.84 |
| DirSAGE | 0.94 | 0.97 | 0.87 | 0.85 | 0.85 | 0.95 | 0.97 | 0.92 |
| DirGAT | 0.99 | 0.99 | 0.96 | 0.96 | 0.98 | 0.99 | 0.99 | 0.99 |
| SAGE · forward-only | 0.86 | 0.92 | 0.79 | 0.84 | 0.76 | 0.92 | 0.92 | 0.90 |
| SAGE · no edge attrs | 0.90 | 0.89 | 0.80 | 0.77 | 0.83 | 0.84 | 0.94 | 0.87 |

## Recall at 1% FPR by account degree (cold-start analysis)

| Model | degree 1-5 | degree 6-15 | degree 16-40 | degree 41+ |
|---|---|---|---|---|
| Rule engine | 0.00 | 0.03 | 0.12 | 0.16 |
| XGBoost · tabular | 0.92 | 0.57 | 0.79 | 0.74 |
| XGBoost · tabular + graph | 0.93 | 0.57 | 0.80 | 0.68 |
| DirSAGE | 0.98 | 0.79 | 0.87 | 0.84 |
| DirGAT | 1.00 | 0.97 | 0.97 | 0.92 |
| SAGE · forward-only | 0.93 | 0.67 | 0.82 | 0.60 |
| SAGE · no edge attrs | 0.97 | 0.66 | 0.79 | 0.86 |

## Runtime (seconds, mean per seed)

| Stage / model | Seconds |
|---|---|
| data | 4.8 |
| graph | 1.7 |
| tabular_features | 10.1 |
| structural_features | 58.0 |
| Rule engine | 0.3 |
| XGBoost · tabular | 7.0 |
| XGBoost · tabular + graph | 11.4 |
| DirSAGE | 92.5 |
| DirGAT | 355.7 |
| SAGE · forward-only | 56.5 |
| SAGE · no edge attrs | 82.9 |

## Figures

![pr_curves](figures/pr_curves.png)
![recall_at_fpr](figures/recall_at_fpr.png)
![recall_by_typology](figures/recall_by_typology.png)
![xgb_graph_importance](figures/xgb_graph_importance.png)
![gnn_training](figures/gnn_training.png)
