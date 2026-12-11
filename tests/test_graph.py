from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from amlgraph.graph import build_graph, pagerank, structural_features
from tests.conftest import make_data


@pytest.fixture()
def toy():
    # 0->1->2->0 is a directed 3-cycle; 3 scatters to 4,5,6 which all gather to 7; 1->0 is reciprocal.
    edges = [(0, 1, 100), (1, 2, 100), (2, 0, 100), (1, 0, 50), (0, 1, 70),
             (3, 4, 10), (3, 5, 10), (3, 6, 10), (4, 7, 9), (5, 7, 9), (6, 7, 9), (8, 8, 5)]
    return make_data(edges, n=9, laundering={0, 1, 2})


def test_collapse_multiedges_and_drop_self_loops(toy):
    g = build_graph(toy.transactions, toy.n_accounts)
    pairs = set(zip(*g.edge_index, strict=True))
    assert (0, 1) in pairs and (8, 8) not in pairs
    assert g.n_edges == 10  # 11 non-self transactions, 0->1 appears twice
    i = [k for k, (u, v) in enumerate(zip(*g.edge_index, strict=True)) if (u, v) == (0, 1)][0]
    assert np.isclose(np.expm1(g.edge_attr[i, 0]), 2)  # log_n_tx
    assert np.isclose(np.expm1(g.edge_attr[i, 1]), 170)  # log_total_usd


def test_structural_motifs(toy):
    g = build_graph(toy.transactions, toy.n_accounts)
    f = structural_features(g, compute_betweenness=False)
    assert f.loc[0, "g_cycles_3"] == 1 and f.loc[1, "g_cycles_3"] == 1 and f.loc[2, "g_cycles_3"] == 1
    assert f.loc[3, "g_cycles_3"] == 0
    assert f.loc[3, "g_max_2path_multiplicity_out"] == 3  # three parallel routes 3 -> {4,5,6} -> 7
    assert f.loc[7, "g_max_2path_multiplicity_in"] == 3
    assert f.loc[0, "g_reciprocal_ties"] == 1
    assert f.loc[0, "g_triangles"] == 1


def test_pagerank_matches_networkx(small_world):
    g = build_graph(small_world.transactions, small_world.n_accounts)
    ours = pagerank(g.adjacency())
    ref = nx.pagerank(g.to_networkx(), alpha=0.85, tol=1e-12)
    np.testing.assert_allclose(ours, np.array([ref[i] for i in range(g.n_nodes)]), atol=1e-6)


def test_clustering_matches_networkx(small_world):
    g = build_graph(small_world.transactions, small_world.n_accounts)
    f = structural_features(g, compute_betweenness=False)
    und = nx.Graph(g.to_networkx().to_undirected())
    ref = nx.clustering(und)
    np.testing.assert_allclose(f["g_clustering"].to_numpy(), [ref[i] for i in range(g.n_nodes)], atol=1e-9)


def test_cycles3_matches_networkx(small_world):
    g = build_graph(small_world.transactions, small_world.n_accounts)
    f = structural_features(g, compute_betweenness=False)
    dg = g.to_networkx()
    counts = np.zeros(g.n_nodes)
    for cyc in nx.simple_cycles(dg, length_bound=3):
        if len(cyc) == 3:
            for v in cyc:
                counts[v] += 1
    np.testing.assert_array_equal(f["g_cycles_3"].to_numpy(), counts)
