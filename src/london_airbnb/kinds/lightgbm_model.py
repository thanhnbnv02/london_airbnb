"""LightGBM on log(price)."""

from typing import TYPE_CHECKING, Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from london_airbnb.kinds.base import BASE_COLUMN, LogPriceModel

# Serving installs no tuning library, so optuna is imported for type hints only.
if TYPE_CHECKING:
    import optuna

MAX_TREES = 3_000
EARLY_STOPPING_ROUNDS = 50


class LightGBMModel(LogPriceModel):
    """LightGBM with squared loss, stopped early on mean absolute log error."""

    default_params = {
        "n_estimators": 600,
        "learning_rate": 0.06,
        "num_leaves": 63,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_lambda": 1.0,
    }

    @staticmethod
    def suggest_params(trial: "optuna.Trial") -> dict[str, Any]:
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 5, 100, log=True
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
        self.regressor = lgb.LGBMRegressor(
            **{**self.params, "n_estimators": n_trees},
            subsample_freq=1,
            metric="l1",
            random_state=0,
            verbosity=-1,
        )
        if eval_set:
            self.regressor.fit(
                features,
                log_price,
                eval_X=eval_set[0],
                eval_y=eval_set[1],
                callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
            )
            self.params["n_estimators"] = self.regressor.best_iteration_
        else:
            self.regressor.fit(features, log_price)

    def contributions(self, table: pd.DataFrame) -> pd.DataFrame:
        """Return LightGBM's built-in TreeSHAP values, which equal ``shap.TreeExplainer``'s."""
        return pd.DataFrame(
            self.regressor.predict(self.transform(table), pred_contrib=True),
            index=table.index,
            columns=[*self.preprocessor.get_feature_names_out(), BASE_COLUMN],
        )
