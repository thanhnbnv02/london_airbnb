"""CatBoost on log(price), with the same one-hot features as the other models (D27)."""

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from london_airbnb.kinds.base import LogPriceModel

# Serving installs no tuning library, so optuna is imported for type hints only.
if TYPE_CHECKING:
    import optuna

MAX_TREES = 3_000
EARLY_STOPPING_ROUNDS = 50


class CatBoostModel(LogPriceModel):
    """CatBoost with squared loss, stopped early on mean absolute log error."""

    default_params = {
        "n_estimators": 1_500,
        "learning_rate": 0.08,
        "depth": 7,
        "l2_leaf_reg": 3.0,
        "random_strength": 1.0,
        "bagging_temperature": 1.0,
    }

    @staticmethod
    def suggest_params(trial: "optuna.Trial") -> dict[str, Any]:
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "depth": trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
            "random_strength": trial.suggest_float(
                "random_strength", 1e-2, 10.0, log=True
            ),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 2.0),
        }

    def fit_regressor(
        self,
        features: np.ndarray,
        log_price: pd.Series,
        eval_set: tuple[np.ndarray, pd.Series] | None,
    ) -> None:
        n_trees = MAX_TREES if eval_set else self.params["n_estimators"]
        self.regressor = CatBoostRegressor(
            **{**self.params, "n_estimators": n_trees},
            loss_function="RMSE",
            eval_metric="MAE",
            bootstrap_type="Bayesian",
            random_seed=0,
            verbose=False,
            # CatBoost otherwise writes a catboost_info/ folder into the repo.
            allow_writing_files=False,
        )
        self.regressor.fit(
            features,
            log_price,
            eval_set=eval_set,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS if eval_set else None,
        )
        if eval_set:
            self.params["n_estimators"] = self.regressor.tree_count_
