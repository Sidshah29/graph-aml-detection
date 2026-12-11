"""amlgraph: graph-based anti-money-laundering detection.

The package is organised as a pipeline:

    data        -> canonical transaction schema, IBM AMLworld adapter, typology simulator
    graph       -> transaction graph construction (multigraph + collapsed CSR) and structural features
    features    -> account-level tabular features (what a non-graph AML system sees)
    models      -> rule engine, XGBoost baselines, direction-aware GraphSAGE / GAT
    evaluation  -> operating-point metrics (recall at fixed FPR), benchmark harness, reports
    explain     -> per-account explanations (feature attributions + evidence subgraph)
    export      -> Neo4j bulk-import export
"""

__version__ = "0.4.0"
