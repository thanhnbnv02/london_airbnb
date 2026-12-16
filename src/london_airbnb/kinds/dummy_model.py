"""The global median price: the floor any model must clear."""

from typing import Self

import numpy as np
import pandas as pd

from london_airbnb.kinds.base import PriceModel


class DummyMedian(PriceModel):
    """Predict the training rows' median price for every listing."""

    can_win = False

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame | None = None) -> Self:
        self.median_price = float(train["price"].median())
        return self

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        return np.full(len(table), self.median_price)
