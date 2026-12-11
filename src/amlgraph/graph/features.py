"""Node-level structural features computed on the collapsed transaction graph.

These are the "graph context" that a tabular AML system does not see. All counts are computed with
sparse linear algebra rather than python loops, so the full feature set runs in seconds on graphs
with hundreds of thousands of edges.

Feature families
----------------
centrality      PageRank (forward and reverse, volume weighted), approximate betweenness, k-core
cycles          reciprocity, directed 3- and 4-cycles through the node (``diag(A^3)``, ``diag(A^4)``)
local density   undirected triangles and clustering coefficient
fan motifs      2-hop reach, and *2-path multiplicity* - the maximum number of distinct
                intermediaries between this node and any single 2-hop target. Scatter-gather and
                gather-scatter schemes produce multiplicities that legitimate payment flows rarely do.
neighbourhood   degree statistics of in- and out-neighbours (fan-out to low-degree "fresh" accounts
                is a mule-recruitment signature)
"""

from __future__ import annotations

import logging

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp

from amlgraph.graph.build import TransactionGraph

logger = logging.getLogger(__name__)


def pagerank(adj: sp.csr_matrix, alpha: float = 0.85, tol: float = 1e-10, max_iter: int = 200) -> np.ndarray:
    """Power-iteration PageRank on a (weighted) adjacency matrix with dangling-node handling."""
    n = adj.shape[0]
    out_w = np.asarray(adj.sum(axis=1)).ravel()
    dangling = out_w == 0
    inv = np.divide(1.0, out_w, out=np.zeros_like(out_w), where=~dangling)
    transition = sp.diags(inv) @ adj  # row-stochastic for non-dangling rows
    transition_t = transition.T.tocsr()
    rank = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        new = alpha * (transition_t @ rank + rank[dangling].sum() / n) + (1 - alpha) / n
        if np.abs(new - rank).sum() < tol:
            rank = new
            break
        rank = new
    return rank


def _row_max(m: sp.csr_matrix) -> np.ndarray:
    m = m.tocsr()
    out = np.zeros(m.shape[0])
    nz = np.diff(m.indptr) > 0
    out[nz] = np.maximum.reduceat(m.data, m.indptr[:-1][nz])
    return out


def _neighbour_degree_stats(adj: sp.csr_matrix, deg: np.ndarray, prefix: str) -> dict[str, np.ndarray]:
    """Mean / min of the (total) degree of each node's neighbours under ``adj`` (rows = node)."""
    k = np.asarray(adj.sum(axis=1)).ravel()
    s = adj @ deg
    mean = np.divide(s, k, out=np.zeros_like(s, dtype=float), where=k > 0)
    m = adj.tocsr().copy()
    m.data = deg[m.indices].astype(float)
    nz = np.diff(m.indptr) > 0
    mn = np.zeros(adj.shape[0])
    mn[nz] = np.minimum.reduceat(m.data, m.indptr[:-1][nz])
    low = adj @ (deg <= 2).astype(float)
    frac_low = np.divide(low, k, out=np.zeros_like(low, dtype=float), where=k > 0)
    return {
        f"{prefix}_nbr_mean_degree": mean,
        f"{prefix}_nbr_min_degree": mn,
        f"{prefix}_nbr_frac_low_degree": frac_low,
    }


def structural_features(
    graph: TransactionGraph,
    betweenness_samples: int = 256,
    compute_betweenness: bool = True,
    seed: int = 0,
) -> pd.DataFrame:
    n = graph.n_nodes
    a = graph.adjacency()
    a.data[:] = 1.0
    at = a.T.tocsr()
    out_deg = np.asarray(a.sum(axis=1)).ravel()
    in_deg = np.asarray(a.sum(axis=0)).ravel()
    deg = out_deg + in_deg
    feats: dict[str, np.ndarray] = {}

    # Centrality ---------------------------------------------------------------------------
    vol = graph.adjacency("log_total_usd")
    feats["pagerank"] = pagerank(vol) * n
    feats["reverse_pagerank"] = pagerank(vol.T.tocsr()) * n

    # Reciprocity and cycles --------------------------------------------------------------
    recip = np.asarray(a.multiply(at).sum(axis=1)).ravel()
    feats["reciprocal_ties"] = recip
    feats["reciprocity"] = np.divide(recip, out_deg, out=np.zeros(n), where=out_deg > 0)
    a2 = (a @ a).tocsr()
    a2.setdiag(0)
    a2.eliminate_zeros()
    feats["cycles_3"] = np.asarray(a2.multiply(at).sum(axis=1)).ravel()
    feats["cycles_4"] = np.asarray(a2.multiply(a2.T).sum(axis=1)).ravel()

    # 2-hop reach and 2-path multiplicity (scatter-gather / gather-scatter signatures) ------
    feats["reach_2hop_out"] = np.diff(a2.indptr).astype(float)
    a2t = a2.T.tocsr()
    feats["reach_2hop_in"] = np.diff(a2t.indptr).astype(float)
    feats["max_2path_multiplicity_out"] = _row_max(a2)
    feats["max_2path_multiplicity_in"] = _row_max(a2t)

    # Undirected triangles / clustering ----------------------------------------------------
    s = ((a + at) > 0).astype(np.float64).tocsr()
    s.setdiag(0)
    s.eliminate_zeros()
    und_deg = np.asarray(s.sum(axis=1)).ravel()
    tri = np.asarray((s @ s).multiply(s).sum(axis=1)).ravel() / 2.0
    feats["triangles"] = tri
    possible = und_deg * (und_deg - 1) / 2.0
    feats["clustering"] = np.divide(tri, possible, out=np.zeros(n), where=possible > 0)

    # Neighbourhood degree statistics -----------------------------------------------------
    feats.update(_neighbour_degree_stats(a, deg, "out"))
    feats.update(_neighbour_degree_stats(at, deg, "in"))

    # k-core and betweenness (networkx) ----------------------------------------------------
    g_und = nx.from_scipy_sparse_array(s)
    core = nx.core_number(g_und)
    feats["k_core"] = np.array([core[i] for i in range(n)], dtype=float)
    if compute_betweenness:
        g_dir = graph.to_networkx()
        k = min(betweenness_samples, n)
        bc = nx.betweenness_centrality(g_dir, k=k, normalized=True, seed=seed)
        feats["betweenness"] = np.array([bc[i] for i in range(n)]) * n
    frame = pd.DataFrame(feats)
    frame.columns = [f"g_{c}" for c in frame.columns]
    logger.info("Computed %d structural features for %d nodes", frame.shape[1], n)
    return frame
