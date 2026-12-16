"""Random forest on log(price)."""

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from london_airbnb.kinds.base import LogPriceModel

# Serving installs no tuning library, so optuna is imported for type hints only.
if TYPE_CHECKING:
    import optuna

N_TREES = 300


class RandomForestModel(LogPriceModel):
    """A forest of a fixed size: more trees only cost time, so the count is not tuned."""

    default_params = {"max_features": 0.33, "min_samples_leaf": 2}

    @staticmethod
    def suggest_params(trial: "optuna.Trial") -> dict[str, Any]:
        return {
            "max_features": trial.suggest_float("max_features", 0.1, 0.8),
            # 1 would grow a tree with a leaf per listing, about 1 GB per forest.
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 20, log=True),
        }

    def fit_regressor(
        self,
        features: np.ndarray,
        log_price: pd.Series,
        eval_set: tuple[np.ndarray, pd.Series] | None,
    ) -> None:
        self.regressor = RandomForestRegressor(
            N_TREES, **self.params, n_jobs=-1, random_state=0
        ).fit(features, log_price)
        # Threads add up the trees in varying order, so predictions would differ between
        # calls in the last decimal places. One thread makes them repeatable.
        self.regressor.set_params(n_jobs=1)
