"""Ridge regression on log(price): the linear benchmark."""

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from london_airbnb.kinds.base import LogPriceModel

# Serving installs no tuning library, so optuna is imported for type hints only.
if TYPE_CHECKING:
    import optuna


class RidgeModel(LogPriceModel):
    """Ridge on imputed, scaled features."""

    preprocessor_kind = "linear"
    default_params = {"alpha": 10.0}

    @staticmethod
    def suggest_params(trial: "optuna.Trial") -> dict[str, Any]:
        return {"alpha": trial.suggest_float("alpha", 1e-2, 1e4, log=True)}

    def fit_regressor(
        self,
        features: np.ndarray,
        log_price: pd.Series,
        eval_set: tuple[np.ndarray, pd.Series] | None,
    ) -> None:
        self.regressor = Ridge(**self.params).fit(features, log_price)
