# Architecture

## Design goals

- Reproducibility: every result traceable to a published synthetic dataset, no proprietary data assumptions
- Honest baselining: tabular XGBoost as the comparator — the baseline most enterprise AML systems already use
- Graph-native modelling: the entire premise is that network topology carries signal that tabular features miss
- Deployable scope: a working pipeline that runs end-to-end on a laptop in under 30 minutes

## System diagram

```mermaid
graph TD
    A[IBM AML Synthetic Dataset<br/>180K transactions, 14K accounts] --> B[Data Loader]
    B --> C[Tabular Features]
    B --> D[Transaction Graph<br/>NetworkX]
    C --> E[XGBoost Baseline]
    D --> F[Graph Features<br/>centrality, motifs]
    D --> G[Node Embeddings<br/>GraphSAGE / GAT]
    F --> H[GNN Classifier]
    G --> H
    E --> I[Comparative Benchmark<br/>precision-recall at fixed FPR]
    H --> I
    I --> J[Streamlit Demo]
    D --> K[Neo4j Visualisation]
```

## Component breakdown

**Data loader.** Pulls the IBM AML synthetic dataset from Kaggle, performs schema validation, and produces two parallel artifacts: a tabular feature matrix and a NetworkX directed multigraph where nodes are accounts and edges are transactions.

**Tabular feature matrix.** Standard AML features — transaction velocity, total volume, deviation from account-level historical norms, counterparty diversity. Engineered without graph context, exactly as a typical rule-based or tabular-ML AML system would see them.

**Transaction graph.** Directed multigraph with timestamped edges. Account-level node attributes (account type, jurisdiction, opening date) and transaction-level edge attributes (amount, currency, channel, declared purpose).

**XGBoost baseline.** Trained on tabular features with class weighting to handle the heavy imbalance (laundering events are <1% of transactions). Hyperparameters tuned via Optuna on a held-out validation slice.

**Graph features layer.** Node-level structural features: PageRank, betweenness centrality, clustering coefficient, ego-network density. Motif counts (triangles, fan-in/fan-out patterns) at the local subgraph level — these are the structural fingerprints of layering schemes.

**GNN models.** Two architectures benchmarked: GraphSAGE (inductive, scalable, simpler) and GAT (attention-weighted, captures heterogeneous edge importance). Both implemented in PyTorch Geometric. Training uses neighbourhood sampling to fit on consumer hardware.

**Benchmark harness.** Reports precision-recall at fixed FPR thresholds (1%, 5%, 10%) — the operationally relevant metric for AML systems where analyst review capacity is the binding constraint.

**Streamlit demo.** Interactive view of the transaction graph, model predictions, and SHAP-style explanations for flagged accounts.

## Key design decisions

- **Synthetic data only.** Real AML data is regulated and unobtainable. The IBM synthetic dataset is the standard public benchmark and is structurally realistic.
- **Directed multigraph, not simple graph.** Multiple transactions between the same pair of accounts are common and informative; a simple graph would discard volume signal.
- **GraphSAGE before GAT.** GraphSAGE trains roughly 4× faster on the dataset and serves as a sanity baseline. GAT is the production target if and where it outperforms.
- **PR at fixed FPR over ROC-AUC.** AUC is misleading on heavily imbalanced data. PR-at-FPR-1% reflects the actual operational constraint (analyst review capacity).

## Open questions

- Temporal modelling: edges have timestamps, but the current GNN treats the graph as static. Investigating temporal graph networks (TGN) for Phase 5.
- Cold-start accounts: nodes with very few transactions have unstable embeddings. Considering a hybrid approach that falls back to tabular features for low-degree nodes.
- Cross-jurisdictional transfer: would a model trained on the IBM dataset generalise to a real bank's transaction graph? The dataset is structurally realistic but not statistically identical to any real population.
