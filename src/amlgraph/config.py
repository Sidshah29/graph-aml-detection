"""Typed run configuration.

Every experiment is driven by a single YAML file (see ``configs/``). The YAML is parsed into
nested dataclasses so that a typo in a key fails loudly instead of silently falling back to a
default. Dotted overrides (``--set gnn.hidden_dim=128``) are supported for sweeps.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

import yaml


@dataclass
class SimulatorConfig:
    n_accounts: int = 20_000
    n_banks: int = 60
    n_days: int = 60
    business_frac: float = 0.15
    merchant_frac_of_business: float = 0.25
    employment_rate: float = 0.7
    # Laundering
    n_schemes: int = 220
    mule_pool_frac: float = 0.012
    mule_reuse_prob: float = 0.55
    structuring_prob: float = 0.45
    reporting_threshold_usd: float = 10_000.0
    # Probability that a laundering account keeps its ordinary activity (camouflage).
    camouflage_prob: float = 0.9
    # Exponent on account turnover when choosing laundering participants (0 = uniform).
    blend_in: float = 0.5
    typology_weights: dict[str, float] = field(
        default_factory=lambda: {
            "fan_out": 1.0,
            "fan_in": 1.0,
            "cycle": 1.0,
            "scatter_gather": 1.0,
            "gather_scatter": 1.0,
            "bipartite": 0.6,
            "stack": 0.6,
            "layering_chain": 1.0,
        }
    )
    start_date: str = "2022-09-01"


@dataclass
class DataConfig:
    source: str = "simulator"  # "simulator" | "ibm"
    ibm_path: str | None = None
    ibm_patterns_path: str | None = None
    ibm_max_rows: int | None = None
    simulator: SimulatorConfig = field(default_factory=SimulatorConfig)


@dataclass
class SplitConfig:
    strategy: str = "stratified"  # "stratified" | "temporal"
    train_frac: float = 0.6
    val_frac: float = 0.2


@dataclass
class FeatureConfig:
    reporting_threshold_usd: float = 10_000.0
    near_threshold_band: float = 0.1
    pass_through_window_hours: float = 48.0
    betweenness_samples: int = 256
    compute_betweenness: bool = True


@dataclass
class RulesConfig:
    large_cash_usd: float = 10_000.0
    structuring_min_count: int = 3
    rapid_movement_ratio: float = 0.8
    high_fan_out: int = 15
    high_fan_in: int = 15


@dataclass
class XGBConfig:
    n_estimators: int = 600
    max_depth: int = 6
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: float = 1.0
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 50
    tune: bool = False
    tune_trials: int = 40


@dataclass
class GNNConfig:
    architectures: list[str] = field(default_factory=lambda: ["sage", "gat"])
    hidden_dim: int = 64
    num_layers: int = 3
    heads: int = 4
    dropout: float = 0.2
    lr: float = 3e-3
    weight_decay: float = 1e-4
    epochs: int = 400
    patience: int = 60
    reverse_edges: bool = True
    use_edge_features: bool = True
    use_graph_features: bool = False


@dataclass
class EvalConfig:
    fpr_targets: list[float] = field(default_factory=lambda: [0.01, 0.05, 0.10])
    precision_at_k: list[int] = field(default_factory=lambda: [100, 250])
    bootstrap: int = 1000
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])


@dataclass
class RunConfig:
    name: str = "default"
    seed: int = 7
    output_dir: str = "artifacts"
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    rules: RulesConfig = field(default_factory=RulesConfig)
    xgb: XGBConfig = field(default_factory=XGBConfig)
    gnn: GNNConfig = field(default_factory=GNNConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.name

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _build(cls: type, values: dict[str, Any] | None, path: str = "") -> Any:
    values = values or {}
    hints = get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise KeyError(f"Unknown config key(s) at '{path or 'root'}': {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name not in values:
            continue
        hint = hints[f.name]
        value = values[f.name]
        if dataclasses.is_dataclass(hint) and isinstance(hint, type):
            kwargs[f.name] = _build(hint, value, f"{path}.{f.name}".lstrip("."))
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def _coerce(raw: str) -> Any:
    return yaml.safe_load(raw)


def apply_overrides(data: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply ``a.b.c=value`` style overrides to a nested dict (values parsed as YAML)."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.path=value, got {item!r}")
        key, raw = item.split("=", 1)
        node = data
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _coerce(raw)
    return data


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> RunConfig:
    raw: dict[str, Any] = {}
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    raw = apply_overrides(raw, overrides)
    return _build(RunConfig, raw)
