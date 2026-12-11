"""Gradient-boosted tree classifiers on account features.

Used twice in the benchmark:

* ``xgb_tabular``  - tabular features only (the strong, widely deployed non-graph baseline);
* ``xgb_graph``    - tabular + structural graph features (the "feature-engineered graph" hybrid,
                     which is the honest competitor a GNN has to beat).

Class imbalance is handled with ``scale_pos_weight``; early stopping monitors validation PR-AUC.
Optional Optuna search tunes depth / learning rate / regularisation on the validation split only.
"""

from __future__ import annotations

import logging
from dataclasses import asdict

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

from amlgraph.config import XGBConfig

logger = logging.getLogger(__name__)


class XGBDetector:
    def __init__(self, cfg: XGBConfig | None = None, seed: int = 0, n_jobs: int = -1) -> None:
        self.cfg = cfg or XGBConfig()
        self.seed = seed
        self.n_jobs = n_jobs
        self.model: xgb.XGBClassifier | None = None
        self.feature_names: list[str] = []
        self.best_params: dict[str, float] = {}

    def _make(self, params: dict, pos_weight: float) -> xgb.XGBClassifier:
        return xgb.XGBClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
            min_child_weight=params["min_child_weight"],
            reg_lambda=params["reg_lambda"],
            scale_pos_weight=pos_weight,
            eval_metric="aucpr",
            early_stopping_rounds=self.cfg.early_stopping_rounds,
            tree_method="hist",
            random_state=self.seed,
            n_jobs=self.n_jobs,
        )

    def fit(self, x_train: pd.DataFrame, y_train: np.ndarray, x_val: pd.DataFrame, y_val: np.ndarray) -> XGBDetector:
        self.feature_names = list(x_train.columns)
        pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        params = {k: v for k, v in asdict(self.cfg).items() if k not in {"tune", "tune_trials", "early_stopping_rounds"}}
        if self.cfg.tune:
            params.update(self._tune(x_train, y_train, x_val, y_val, pos_weight))
        self.best_params = params
        self.model = self._make(params, pos_weight)
        self.model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
        logger.info("XGB best iteration %s (val PR-AUC %.4f)", self.model.best_iteration,
                    average_precision_score(y_val, self.predict_proba(x_val)))
        return self

    def _tune(self, x_train, y_train, x_val, y_val, pos_weight: float) -> dict:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": 1000,
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 20, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            }
            model = self._make(params, pos_weight)
            model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
            return average_precision_score(y_val, model.predict_proba(x_val)[:, 1])

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.seed))
        study.optimize(objective, n_trials=self.cfg.tune_trials)
        logger.info("Optuna best val PR-AUC %.4f with %s", study.best_value, study.best_params)
        return {**study.best_params, "n_estimators": 1000}

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "fit() first"
        return self.model.predict_proba(x[self.feature_names])[:, 1]

    def contributions(self, x: pd.DataFrame) -> pd.DataFrame:
        """Exact TreeSHAP attributions (log-odds space) via xgboost's ``pred_contribs``."""
        assert self.model is not None
        booster = self.model.get_booster()
        dm = xgb.DMatrix(x[self.feature_names], feature_names=self.feature_names)
        contrib = booster.predict(dm, pred_contribs=True, iteration_range=(0, self.model.best_iteration + 1))
        return pd.DataFrame(contrib, index=x.index, columns=[*self.feature_names, "bias"])

    def feature_importance(self) -> pd.Series:
        assert self.model is not None
        gain = self.model.get_booster().get_score(importance_type="total_gain")
        return pd.Series(gain).reindex(self.feature_names).fillna(0.0).sort_values(ascending=False)
