"""
IBM AML Synthetic Dataset loader.

Downloads (if needed) and loads the dataset, producing both a tabular
feature matrix and a NetworkX transaction graph.
"""

from __future__ import annotations

import logging
from pathlib import Path

import networkx as nx
import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path("data/raw")
DATASET_URL = "https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml"


class AMLDataLoader:
    """Loads the IBM AML synthetic dataset into tabular + graph representations."""

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def download(self) -> None:
        """Download the dataset from Kaggle. Requires kaggle CLI configured."""
        logger.info("Dataset must be downloaded manually from: %s", DATASET_URL)
        logger.info("Place the CSV under: %s", self.data_dir)
        # TODO: integrate kaggle API once user authenticates locally
        raise NotImplementedError("Manual download required for now")

    def load_tabular(self) -> pd.DataFrame:
        """Load the dataset as a flat dataframe of transactions."""
        csv_path = self.data_dir / "transactions.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Dataset not found at {csv_path}. Run with --download first."
            )
        df = pd.read_csv(csv_path, parse_dates=["timestamp"])
        return df

    def build_graph(self, df: pd.DataFrame) -> nx.MultiDiGraph:
        """Construct a directed multigraph from the transactions dataframe."""
        graph = nx.MultiDiGraph()
        for _, row in df.iterrows():
            graph.add_edge(
                row["from_account"],
                row["to_account"],
                amount=row["amount"],
                currency=row["currency"],
                timestamp=row["timestamp"],
                is_laundering=row.get("is_laundering", 0),
            )
        return graph

    def engineer_tabular_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute account-level tabular features (velocity, volume, etc.)."""
        # TODO: full feature engineering pass — placeholder shows shape
        features = df.groupby("from_account").agg(
            tx_count=("amount", "count"),
            total_volume=("amount", "sum"),
            avg_amount=("amount", "mean"),
            unique_counterparties=("to_account", "nunique"),
        ).reset_index()
        return features


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    loader = AMLDataLoader()
    df = loader.load_tabular()
    graph = loader.build_graph(df)
    features = loader.engineer_tabular_features(df)
    logger.info(
        "Loaded %d transactions across %d accounts; graph has %d nodes, %d edges",
        len(df), df["from_account"].nunique(), graph.number_of_nodes(), graph.number_of_edges(),
    )
    logger.info("Engineered %d tabular features", len(features.columns) - 1)


if __name__ == "__main__":
    main()