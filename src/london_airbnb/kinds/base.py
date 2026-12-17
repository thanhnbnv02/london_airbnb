"""The contract every model kind implements, and the shared log(price) pipeline."""

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import joblib
import numpy as np
import pandas as pd

from london_airbnb.modeling import make_preprocessor, model_frame

# Serving installs no tuning library, so optuna is imported for type hints only.
if TYPE_CHECKING:
    import optuna

MODELS_DIR = Path("models")
MODEL_FILE = "model.joblib"
CARD_FILE = "card.json"
BASE_COLUMN = "base"


class PriceModel(ABC):
    """A model that predicts nightly prices in pounds for modelling-table rows."""

    can_win: ClassVar[bool] = True
    """False for benchmarks, which cannot give separate weekday and weekend rates."""

    default_params: ClassVar[dict[str, Any]] = {}
    """Starting hyperparameters. Empty for models with nothing to tune."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = {**self.default_params, **(params or {})}

    @staticmethod
    def suggest_params(trial: "optuna.Trial") -> dict[str, Any]:
        """Return the hyperparameters to try in ``trial``."""
        raise NotImplementedError("this kind has no hyperparameters to tune")

    @abstractmethod
    def fit(self, train: pd.DataFrame, validation: pd.DataFrame | None = None) -> Self:
        """Fit on ``train`` rows and return the model.

        Boosting models stop early on ``validation`` when it is given, and
        record the number of trees they kept in ``params``. Others ignore it.
        """

    @abstractmethod
    def predict(self, table: pd.DataFrame) -> np.ndarray:
        """Return the predicted nightly price in pounds for each row."""

    def contributions(self, table: pd.DataFrame) -> pd.DataFrame:
        """Return what each input adds to each row's predicted log(price), on ``table``'s index.

        There is one column per preprocessed feature (``<block>__<name>``) and a
        ``BASE_COLUMN`` with the average listing's log(price). A row sums to its
        predicted log(price).
        """
        raise NotImplementedError(f"{type(self).__name__} cannot explain its rates")

    def save(self, model_dir: Path) -> None:
        """Write the fitted model into ``model_dir``."""
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, model_dir / MODEL_FILE)


def load_model(model_dir: Path) -> PriceModel:
    """Return the model saved in ``model_dir``."""
    return joblib.load(model_dir / MODEL_FILE)


def hash_model(kind: str, model_dir: Path) -> str:
    """Return ``<kind>@<hash>`` of the saved model file."""
    digest = hashlib.md5((model_dir / MODEL_FILE).read_bytes()).hexdigest()
    return f"{kind}@{digest[:8]}"


class LogPriceModel(PriceModel):
    """A regressor trained with squared loss on log(price), behind the no-leak contract."""

    preprocessor_kind: ClassVar[Literal["linear", "tree"]] = "tree"

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame | None = None) -> Self:
        self.preprocessor = make_preprocessor(self.preprocessor_kind)
        features = self.preprocessor.fit_transform(model_frame(train))
        eval_set = None
        if validation is not None:
            eval_set = (self.transform(validation), np.log(validation["price"]))
        self.fit_regressor(features, np.log(train["price"]), eval_set)
        return self

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        return np.exp(self.regressor.predict(self.transform(table)))

    def transform(self, table: pd.DataFrame) -> np.ndarray:
        """Return the regressor's input matrix for ``table``."""
        return self.preprocessor.transform(model_frame(table))

    @abstractmethod
    def fit_regressor(
        self,
        features: np.ndarray,
        log_price: pd.Series,
        eval_set: tuple[np.ndarray, pd.Series] | None,
    ) -> None:
        """Fit ``self.regressor``, stopping early on ``eval_set`` if supported."""
