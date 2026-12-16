"""XGBoost on log(price)."""

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xgboost as xgb

from london_airbnb.kinds.base import LogPriceModel

# Serving installs no tuning library, so optuna is imported for type hints only.
if TYPE_CHECKING:
    import optuna

MAX_TREES = 3_000
EARLY_STOPPING_ROUNDS = 50


class XGBoostModel(LogPriceModel):
    """XGBoost with squared loss, stopped early on mean absolute log error."""

    default_params = {
        "n_estimators": 600,
        "learning_rate": 0.06,
        "max_depth": 7,
        "min_child_weight": 5.0,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_lambda": 1.0,
    }

    @staticmethod
    def suggest_params(trial: "optuna.Trial") -> dict[str, Any]:
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 11),
            "min_child_weight": trial.suggest_float(
                "min_child_weight", 1.0, 100.0, log=True
            ),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
        }

    def fit_regressor(
        self,
        features: np.ndarray,
        log_price: pd.Series,
        eval_set: tuple[np.ndarray, pd.Series] | None,
    ) -> None:
        n_trees = MAX_TREES if eval_set else self.params["n_estimators"]
        self.regressor = xgb.XGBRegressor(
            **{**self.params, "n_estimators": n_trees},
            eval_metric="mae",
            early_stopping_rounds=EARLY_STOPPING_ROUNDS if eval_set else None,
            random_state=0,
        )
        self.regressor.fit(
            features,
            log_price,
            eval_set=[eval_set] if eval_set else None,
            verbose=False,
        )
        if eval_set:
            # best_iteration counts from 0; LightGBM's and the parameter count from 1.
            self.params["n_estimators"] = self.regressor.best_iteration + 1
