"""Direction-aware, edge-attributed GNNs for account classification, in plain PyTorch.

Why not off-the-shelf ``SAGEConv`` / ``GATConv``?
    Money-laundering patterns are *directed*: a fan-out source and a fan-in sink have identical
    undirected neighbourhoods but opposite roles. Standard message passing only aggregates along
    edge direction (in-neighbours), so a node never "sees" where its money goes. Following
    Egressy et al. (2024, "Provably Powerful Graph Neural Networks for Directed Multigraphs"),
    every layer here aggregates the **incoming and outgoing** neighbourhoods with separate weights
    (reverse message passing). Edge transaction summaries (count, volume, channel mix, timing)
    enter in two places: as volume weights on the aggregation operator and as per-direction
    aggregated edge descriptors on the input. The attention model also uses them in its logits.

Architectures
    ``sage``  DirSAGE: volume-weighted mean aggregation per direction, implemented as two CSR
              sparse-dense products per layer (fast on CPU: no per-edge tensors are materialised).
    ``gat``   DirGAT: multi-head additive attention per direction (Velickovic et al. 2018) with an
              edge-feature term in the logits, so the model learns *which* counterparties matter.

Both use residual connections, LayerNorm and jumping-knowledge readout (all layer outputs are
concatenated before the classifier), which limits over-smoothing around high-degree merchants.
Only ``torch`` is required; no compiled graph library.
"""

from __future__ import annotations

import logging
import math
import time
import warnings
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import Tensor, nn

from amlgraph.config import GNNConfig

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta.*")
warnings.filterwarnings("ignore", message=".*Sparse invariant checks.*")


# ----------------------------------------------------------------------------- scatter helpers
def scatter_sum(src: Tensor, index: Tensor, n: int) -> Tensor:
    out = src.new_zeros((n, *src.shape[1:]))
    return out.index_add_(0, index, src)


def scatter_mean(src: Tensor, index: Tensor, n: int) -> Tensor:
    total = scatter_sum(src, index, n)
    count = scatter_sum(torch.ones_like(index, dtype=src.dtype), index, n).clamp_min(1.0)
    return total / count.view(-1, *([1] * (src.dim() - 1)))


def scatter_max(src: Tensor, index: Tensor, n: int) -> Tensor:
    out = src.new_full((n, *src.shape[1:]), float("-inf"))
    idx = index.view(-1, *([1] * (src.dim() - 1))).expand_as(src)
    out = out.scatter_reduce(0, idx, src, reduce="amax", include_self=True)
    return torch.where(torch.isinf(out), torch.zeros_like(out), out)


def segment_softmax(logits: Tensor, index: Tensor, n: int) -> Tensor:
    """Softmax of ``logits`` (E, H) over edges grouped by ``index`` (numerically stable)."""
    max_per = scatter_max(logits.detach(), index, n)
    exp = torch.exp(logits - max_per[index])
    denom = scatter_sum(exp, index, n)[index].clamp_min(1e-16)
    return exp / denom


# ----------------------------------------------------------------------------- graph cache
@dataclass
class GraphTensors:
    """Everything the layers need about the graph, precomputed once per training run."""

    n: int
    src: Tensor  # (E,)
    dst: Tensor  # (E,)
    edge_attr: Tensor  # (E, F) scaled
    agg_in: Tensor  # CSR (n, n): row v averages over in-neighbours u -> v
    agg_out: Tensor  # CSR (n, n): row v averages over out-neighbours v -> w

    @staticmethod
    def build(edge_index: np.ndarray, edge_attr: np.ndarray, weight: np.ndarray | None = None) -> GraphTensors:
        n = int(edge_index.max()) + 1 if edge_index.size else 0
        return GraphTensors.build_n(edge_index, edge_attr, n, weight)

    @staticmethod
    def build_n(edge_index: np.ndarray, edge_attr: np.ndarray, n: int, weight: np.ndarray | None = None) -> GraphTensors:
        src = torch.from_numpy(np.ascontiguousarray(edge_index[0])).long()
        dst = torch.from_numpy(np.ascontiguousarray(edge_index[1])).long()
        w = torch.ones(len(src)) if weight is None else torch.from_numpy(weight.astype(np.float32))

        def normalised(rows: Tensor, cols: Tensor) -> Tensor:
            denom = torch.zeros(n).index_add_(0, rows, w).clamp_min(1e-12)
            vals = w / denom[rows]
            return torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (n, n)).coalesce().to_sparse_csr()

        return GraphTensors(n, src, dst, torch.from_numpy(edge_attr.astype(np.float32)),
                            normalised(dst, src), normalised(src, dst))

    def node_edge_summary(self) -> Tensor:
        """Mean incoming and outgoing edge descriptors per node, shape (n, 2F)."""
        return torch.cat([scatter_mean(self.edge_attr, self.dst, self.n),
                          scatter_mean(self.edge_attr, self.src, self.n)], dim=-1)


# ----------------------------------------------------------------------------- layers
class DirSAGEConv(nn.Module):
    """h' = W_self h + W_in (mean_in h) + W_out (mean_out h), means volume-weighted."""

    def __init__(self, dim: int, reverse: bool = True) -> None:
        super().__init__()
        self.reverse = reverse
        self.self_lin = nn.Linear(dim, dim)
        self.lin_in = nn.Linear(dim, dim, bias=False)
        self.lin_out = nn.Linear(dim, dim, bias=False) if reverse else None

    def forward(self, h: Tensor, g: GraphTensors, e: Tensor | None = None) -> Tensor:
        out = self.self_lin(h) + self.lin_in(torch.sparse.mm(g.agg_in, h))
        if self.lin_out is not None:
            out = out + self.lin_out(torch.sparse.mm(g.agg_out, h))
        return out


class _DirAttention(nn.Module):
    """Additive multi-head attention for one direction (messages flow ``send -> recv``)."""

    def __init__(self, dim: int, edge_dim: int, heads: int) -> None:
        super().__init__()
        assert dim % heads == 0, "hidden_dim must be divisible by heads"
        self.heads, self.d = heads, dim // heads
        self.lin = nn.Linear(dim, dim, bias=False)
        self.att_send = nn.Parameter(torch.empty(heads, self.d))
        self.att_recv = nn.Parameter(torch.empty(heads, self.d))
        self.att_edge = nn.Linear(edge_dim, heads, bias=False)
        nn.init.xavier_uniform_(self.att_send)
        nn.init.xavier_uniform_(self.att_recv)
        self.last_attention: Tensor | None = None

    def forward(self, h: Tensor, e: Tensor, send: Tensor, recv: Tensor) -> Tensor:
        n = h.shape[0]
        q = self.lin(h).view(n, self.heads, self.d)
        s = (q * self.att_send).sum(-1)  # (n, H): computed per node, gathered per edge (cheap)
        r = (q * self.att_recv).sum(-1)
        logits = nn.functional.leaky_relu(s[send] + r[recv] + self.att_edge(e), 0.2)
        alpha = segment_softmax(logits, recv, n)  # (E, H)
        self.last_attention = alpha.detach()
        msg = q[send] * alpha.unsqueeze(-1)  # (E, H, d)
        return scatter_sum(msg.reshape(len(send), self.heads * self.d), recv, n)


class DirGATConv(nn.Module):
    def __init__(self, dim: int, edge_dim: int, heads: int = 4, reverse: bool = True) -> None:
        super().__init__()
        self.reverse = reverse
        self.self_lin = nn.Linear(dim, dim)
        self.att_in = _DirAttention(dim, edge_dim, heads)
        self.att_out = _DirAttention(dim, edge_dim, heads) if reverse else None

    def forward(self, h: Tensor, g: GraphTensors, e: Tensor | None = None) -> Tensor:
        out = self.self_lin(h) + self.att_in(h, e, g.src, g.dst)
        if self.att_out is not None:
            out = out + self.att_out(h, e, g.dst, g.src)
        return out


class AccountGNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        edge_dim: int,
        hidden: int = 64,
        layers: int = 3,
        arch: str = "sage",
        heads: int = 4,
        dropout: float = 0.2,
        reverse: bool = True,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        if arch == "sage":
            self.convs = nn.ModuleList(DirSAGEConv(hidden, reverse) for _ in range(layers))
        elif arch == "gat":
            self.convs = nn.ModuleList(DirGATConv(hidden, edge_dim, heads, reverse) for _ in range(layers))
        else:
            raise ValueError(f"unknown architecture {arch!r}")
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden * (layers + 1), hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def embed(self, x: Tensor, g: GraphTensors) -> Tensor:
        h = self.encoder(x)
        reps = [h]
        for conv, norm in zip(self.convs, self.norms, strict=True):
            h = h + self.dropout(torch.relu(norm(conv(h, g, g.edge_attr))))
            reps.append(h)
        return torch.cat(reps, dim=-1)

    def forward(self, x: Tensor, g: GraphTensors) -> Tensor:
        return self.head(self.embed(x, g)).squeeze(-1)


# ----------------------------------------------------------------------------- training
def robust_scale(x: np.ndarray) -> np.ndarray:
    """Signed log1p followed by standardisation; robust to the heavy tails of monetary features."""
    x = np.sign(x) * np.log1p(np.abs(x))
    mu, sd = x.mean(axis=0), x.std(axis=0)
    return ((x - mu) / np.where(sd > 1e-8, sd, 1.0)).astype(np.float32)


@dataclass
class GNNResult:
    scores: np.ndarray
    embeddings: np.ndarray
    best_epoch: int
    best_val_ap: float
    train_seconds: float
    history: list[dict[str, float]]


class GNNTrainer:
    """Full-batch training with class-weighted BCE and early stopping on validation PR-AUC."""

    def __init__(self, cfg: GNNConfig, arch: str, seed: int = 0, device: str = "cpu") -> None:
        self.cfg, self.arch, self.seed, self.device = cfg, arch, seed, torch.device(device)
        self.model: AccountGNN | None = None
        self.graph: GraphTensors | None = None

    def prepare_inputs(self, x: np.ndarray, edge_index: np.ndarray, edge_attr: np.ndarray) -> tuple[Tensor, GraphTensors]:
        cfg, n = self.cfg, x.shape[0]
        if cfg.use_edge_features:
            ea = robust_scale(edge_attr)
            # Volume-weighted aggregation: column 1 of the edge summary is log total USD.
            weight = edge_attr[:, 1].astype(np.float32) + 1e-3
        else:
            ea = np.zeros((edge_attr.shape[0], 1), np.float32)
            weight = None
        g = GraphTensors.build_n(edge_index, ea, n, weight)
        xt = torch.from_numpy(robust_scale(x))
        if cfg.use_edge_features:
            xt = torch.cat([xt, g.node_edge_summary()], dim=-1)
        return xt, g

    def fit_predict(
        self,
        x: np.ndarray,
        edge_index: np.ndarray,
        edge_attr: np.ndarray,
        y: np.ndarray,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
    ) -> GNNResult:
        cfg = self.cfg
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)  # noqa: NPY002 - seeds any legacy global-RNG use downstream
        xt, g = self.prepare_inputs(x, edge_index, edge_attr)
        self.graph = g
        yt = torch.from_numpy(y.astype(np.float32))
        tr = torch.from_numpy(train_idx).long()

        self.model = AccountGNN(
            xt.shape[1], g.edge_attr.shape[1], cfg.hidden_dim, cfg.num_layers, self.arch, cfg.heads,
            cfg.dropout, cfg.reverse_edges,
        )
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        pos = float(y[train_idx].sum())
        pos_weight = torch.tensor(math.sqrt((len(train_idx) - pos) / max(pos, 1.0)))
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        best_ap, best_epoch, best_state = -1.0, 0, None
        history: list[dict[str, float]] = []
        start = time.perf_counter()
        for epoch in range(cfg.epochs):
            self.model.train()
            opt.zero_grad()
            loss = loss_fn(self.model(xt, g)[tr], yt[tr])
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
            opt.step()

            self.model.eval()
            with torch.no_grad():
                scores = torch.sigmoid(self.model(xt, g)).numpy()
            val_ap = float(average_precision_score(y[val_idx], scores[val_idx]))
            history.append({"epoch": epoch, "loss": float(loss.item()), "val_ap": val_ap})
            if val_ap > best_ap:
                best_ap, best_epoch = val_ap, epoch
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            elif epoch - best_epoch >= cfg.patience:
                break
        elapsed = time.perf_counter() - start
        assert best_state is not None
        self.model.load_state_dict(best_state)
        self.model.eval()
        with torch.no_grad():
            emb = self.model.embed(xt, g)
            scores = torch.sigmoid(self.model.head(emb).squeeze(-1)).numpy()
        logger.info("%s: best val PR-AUC %.4f at epoch %d (%d epochs, %.1fs)",
                    self.arch, best_ap, best_epoch, len(history), elapsed)
        return GNNResult(scores, emb.numpy(), best_epoch, best_ap, elapsed, history)
