"""Export a run to Neo4j.

Two paths:

* ``export_csv`` writes ``neo4j-admin database import`` files (header-typed CSVs). This is the fast
  path for millions of transactions and needs no running database.
* ``load_bolt`` pushes the same data through the Python driver in batches (``UNWIND``), for a
  running Community Edition instance (``docker run -p7687:7687 neo4j:5``).

Accounts carry their model scores, so investigators can run Cypher such as the queries in
``CYPHER_QUERIES`` (also written to ``queries.cypher``).
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

CYPHER_QUERIES = """// Top-scored accounts and their direct counterparties
MATCH (a:Account) WHERE a.score_gnn_sage > 0.9
MATCH (a)-[t:TRANSFER]-(b:Account)
RETURN a, t, b LIMIT 300;

// Directed cycles of length 3-6 among high-risk accounts (round-tripping)
MATCH p = (a:Account)-[:TRANSFER*3..6]->(a)
WHERE a.score_gnn_sage > 0.7 AND all(n IN nodes(p) WHERE n.score_gnn_sage > 0.3)
RETURN p LIMIT 25;

// Scatter-gather: one source reaching one destination through >= 4 distinct intermediaries
MATCH (s:Account)-[:TRANSFER]->(m:Account)-[:TRANSFER]->(d:Account)
WHERE s <> d
WITH s, d, count(DISTINCT m) AS routes
WHERE routes >= 4
RETURN s.account_id, d.account_id, routes ORDER BY routes DESC LIMIT 25;

// Structuring: accounts sending 3+ transfers just under the 10k reporting threshold
MATCH (a:Account)-[t:TRANSFER]->()
WHERE 9000 <= t.amount_usd < 10000
WITH a, count(t) AS near
WHERE near >= 3
RETURN a.account_id, near, a.score_gnn_sage ORDER BY near DESC;
"""


def _account_frame(run_dir: Path) -> pd.DataFrame:
    accounts = pd.read_parquet(run_dir / "data" / "accounts.parquet")
    scores = pd.read_parquet(run_dir / "scores.parquet")
    keep = ["account", *[c for c in scores.columns if c.startswith("score_")]]
    frame = accounts.merge(scores[keep], on="account", how="left")
    return frame


def export_csv(run_dir: str | Path, out_dir: str | Path | None = None) -> Path:
    run_dir = Path(run_dir)
    out = Path(out_dir) if out_dir else run_dir / "neo4j"
    out.mkdir(parents=True, exist_ok=True)
    acc = _account_frame(run_dir)
    nodes = pd.DataFrame({"account:ID": acc["account"], "account_id": acc["account_id"],
                          "bank:int": acc["bank"], "label:int": acc["label"]})
    for c in acc.columns:
        if c.startswith("score_"):
            nodes[f"{c}:float"] = acc[c].round(6)
    nodes[":LABEL"] = "Account"
    nodes.to_csv(out / "accounts.csv", index=False)

    tx = pd.read_parquet(run_dir / "data" / "transactions.parquet")
    rels = pd.DataFrame({
        ":START_ID": tx["src"], ":END_ID": tx["dst"], "tx_id:long": tx["tx_id"],
        "timestamp:datetime": tx["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "amount_usd:float": tx["amount_usd"], "payment_format": tx["payment_format"].astype(str),
        "currency_paid": tx["currency_paid"].astype(str), "is_laundering:int": tx["is_laundering"],
        ":TYPE": "TRANSFER",
    })
    rels.to_csv(out / "transfers.csv", index=False)
    (out / "queries.cypher").write_text(CYPHER_QUERIES, encoding="utf-8")
    (out / "IMPORT.md").write_text(
        "neo4j-admin database import full --nodes=accounts.csv --relationships=transfers.csv neo4j\n",
        encoding="utf-8",
    )
    logger.info("Wrote %d nodes and %d relationships to %s", len(nodes), len(rels), out)
    return out


def load_bolt(run_dir: str | Path, uri: str, user: str, password: str, batch: int = 10_000) -> None:  # pragma: no cover
    from neo4j import GraphDatabase

    run_dir = Path(run_dir)
    acc = _account_frame(run_dir)
    tx = pd.read_parquet(run_dir / "data" / "transactions.parquet")
    driver = GraphDatabase.driver(uri, auth=(user, password))
    with driver.session() as session:
        session.run("CREATE CONSTRAINT account_id IF NOT EXISTS FOR (a:Account) REQUIRE a.account IS UNIQUE")
        rows = acc.to_dict("records")
        for i in range(0, len(rows), batch):
            session.run("UNWIND $rows AS r MERGE (a:Account {account: r.account}) SET a += r", rows=rows[i:i + batch])
        cols = ["src", "dst", "tx_id", "amount_usd", "is_laundering"]
        trows = tx[cols].assign(ts=tx["timestamp"].astype(str), fmt=tx["payment_format"].astype(str)).to_dict("records")
        for i in range(0, len(trows), batch):
            session.run(
                "UNWIND $rows AS r MATCH (a:Account {account: r.src}), (b:Account {account: r.dst}) "
                "CREATE (a)-[:TRANSFER {tx_id: r.tx_id, amount_usd: r.amount_usd, timestamp: datetime(r.ts), "
                "payment_format: r.fmt, is_laundering: r.is_laundering}]->(b)",
                rows=trows[i:i + batch],
            )
    driver.close()
