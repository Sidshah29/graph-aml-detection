# Reproducing the results

All commands are run from the repository root. Timings are from a 4-core laptop CPU, no GPU.

## 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,app,tune]"
pytest -p no:warnings                  # 30 tests, about 1 minute
```

## 2. Headline benchmark (simulator, 20K accounts)

```bash
amlgraph benchmark -c configs/default.yaml
python scripts/publish_results.py artifacts/sim-20k   # copy report + figures into docs/results/
```

This writes `artifacts/sim-20k/` with these files:

| file | content |
|---|---|
| `report.md` | all tables shown in RESULTS.md |
| `metrics.json` | every number, the full resolved config, and training curves |
| `results_per_seed.csv` | one row per (model, seed) |
| `scores.parquet` | every account's score from every model (seed 0), plus its split |
| `features.parquet` | the 74-column feature matrix |
| `xgb_graph.json` | the trained XGBoost model, used by case files |
| `figures/*.png` | PR curves, recall at FPR, per-typology heatmap, importances, training curves |

Variants are run with overrides. Nothing needs editing:

```bash
amlgraph benchmark -c configs/default.yaml --set name=sim-20k-temporal --set split.strategy=temporal
amlgraph benchmark -c configs/default.yaml --set name=gnn-plus-feats --set gnn.use_graph_features=true
amlgraph benchmark -c configs/default.yaml --set xgb.tune=true --set xgb.tune_trials=60
```

## 3. Robustness sweep

```bash
python scripts/robustness_sweep.py --out docs/results/robustness.csv
```

## 4. IBM AMLworld

```bash
pip install kaggle        # API token in ~/.kaggle/kaggle.json
amlgraph download-ibm --dest data/raw
amlgraph benchmark -c configs/ibm_hi_small.yaml
```

HI-Small has about 5M transactions and 515K accounts. Structural features plus full-batch GNN
training need roughly 16 GB RAM. On smaller machines, set `--set data.ibm_max_rows=1000000`.

## 5. Investigating alerts

```bash
amlgraph top     --run artifacts/sim-20k --model gnn_sage -n 25
amlgraph explain --run artifacts/sim-20k --account <index>
streamlit run app/streamlit_app.py -- --run artifacts/sim-20k
amlgraph export-neo4j --run artifacts/sim-20k      # then: neo4j-admin database import full ...
```
