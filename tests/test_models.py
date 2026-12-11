from __future__ import annotations

import numpy as np
import torch

from amlgraph.config import GNNConfig
from amlgraph.models.gnn import (
    AccountGNN,
    GNNTrainer,
    GraphTensors,
    scatter_max,
    scatter_mean,
    segment_softmax,
)


def test_scatter_ops():
    src = torch.tensor([[1.0], [3.0], [5.0]])
    idx = torch.tensor([0, 0, 2])
    assert torch.allclose(scatter_mean(src, idx, 3), torch.tensor([[2.0], [0.0], [5.0]]))
    assert torch.allclose(scatter_max(src, idx, 3), torch.tensor([[3.0], [0.0], [5.0]]))
    att = segment_softmax(torch.tensor([[0.0], [0.0], [7.0]]), idx, 3)
    assert torch.allclose(att.squeeze(), torch.tensor([0.5, 0.5, 1.0]))


def _star(direction: str):
    """Node 0 is a hub; with 'out' it pays the leaves, with 'in' it is paid by them."""
    leaves = np.arange(1, 6)
    hub = np.zeros(5, dtype=np.int64)
    ei = np.vstack([hub, leaves]) if direction == "out" else np.vstack([leaves, hub])
    return ei


def test_reverse_message_passing_distinguishes_direction():
    """A forward-only MPNN sees nothing at a pure source; the reverse channel does."""
    torch.manual_seed(0)
    x = torch.zeros(6, 4)
    x[1:] = 1.0  # leaves carry signal, hub does not
    star = GraphTensors.build_n(_star("out"), np.ones((5, 2), np.float32), 6)
    empty = GraphTensors.build_n(np.zeros((2, 0), np.int64), np.zeros((0, 2), np.float32), 6)
    for arch in ("sage", "gat"):
        for reverse, should_differ in ((False, False), (True, True)):
            torch.manual_seed(0)
            model = AccountGNN(4, 2, hidden=8, layers=1, arch=arch, heads=2, reverse=reverse).eval()
            h_out = model.embed(x, star)[0]
            h_iso = model.embed(x, empty)[0]
            assert bool(not torch.allclose(h_out, h_iso, atol=1e-6)) == should_differ, (arch, reverse)


def test_gnn_learns_neighbour_label_signal():
    """Positives are only identifiable through *who they pay*: each sends to 'marked' accounts.

    Own features carry no signal, and the marked accounts sit on the *outgoing* side, so this also
    exercises the reverse (out-neighbour) channel."""
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.15).astype(np.int64)
    pos = np.flatnonzero(y)
    marked = rng.choice(np.flatnonzero(y == 0), 20, replace=False)
    edges = [(rng.integers(n), rng.integers(n)) for _ in range(1200)]
    edges += [(p, m) for p in pos for m in rng.choice(marked, 3, replace=False)]
    ei = np.array(edges, dtype=np.int64).T
    x = rng.normal(size=(n, 6)).astype(np.float32)
    x[marked, 0] += 4.0  # only the counterparties are distinguishable
    ea = np.ones((ei.shape[1], 2), dtype=np.float32)
    idx = rng.permutation(n)
    cfg = GNNConfig(hidden_dim=16, num_layers=2, epochs=120, patience=120, heads=2, lr=0.01)
    for arch in ("sage", "gat"):
        res = GNNTrainer(cfg, arch, seed=0).fit_predict(x, ei, ea, y, idx[:240], idx[240:320])
        assert res.best_val_ap > 0.6, arch
        assert res.scores.shape == (n,) and np.isfinite(res.scores).all()
