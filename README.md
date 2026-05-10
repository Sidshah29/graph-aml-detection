# Graph-Based AML Transaction Monitoring

> A graph anomaly detection system for cross-border transaction networks, identifying structuring and layering patterns that traditional rule-based AML systems miss.

**Status:** Active development. Architecture finalised. XGBoost baseline scaffolded. GNN layer queued for Phase 3.

## What this is

A reproducible AML pipeline built on the IBM synthetic AML dataset (~180K transactions across 14K accounts). Builds a transaction graph, computes node and edge embeddings via a graph neural network, and surfaces structuring patterns that fixed-threshold rule engines and tabular ML baselines miss.

## Why this exists

The AML tooling market is dominated by rule-based systems (false positive rates of 90–95% are industry-standard) and tabular ML approaches that ignore network structure. Real laundering — structuring, layering, smurfing — is a _graph topology_ phenomenon. The vendors building this for banks (Hummingbird, Alloy, ComplyAdvantage) charge enterprise prices and rarely publish methodology. This project demonstrates the methodology openly on synthetic data, with reproducible benchmarks against an XGBoost baseline. Same graph-anomaly approach extends to fraud-network analysis, insider-trading pattern discovery, and editorial source-relationship mapping.

## Architecture summary

See [ARCHITECTURE.md](./ARCHITECTURE.md) for full design notes and rationale.

## Stack

Python 3.11+, NetworkX, PyTorch Geometric (GraphSAGE / GAT), XGBoost, Neo4j (community edition), Streamlit, IBM AML synthetic dataset (Kaggle, public).

## Roadmap

- [x] Phase 1: Architecture + base scaffold
- [x] Phase 2: Dataset ingest + graph construction
- [ ] Phase 3: XGBoost baseline (tabular features)
- [ ] Phase 4: GraphSAGE / GAT GNN training
- [ ] Phase 5: Comparative benchmark harness
- [ ] Phase 6: Streamlit demo + Neo4j visualisation

## Reproducibility

```bash
git clone https://github.com/<handle>/graph-aml-detection
cd graph-aml-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.data_loader --download
python -m src.baseline_xgboost
python -m src.gnn_train
python -m src.evaluate
```

## Author

Siddharth Shah · [siddharthgshah.com](https://siddharthgshah.com) · [linkedin.com/in/siddharth29shah](https://linkedin.com/in/siddharth29shah)
