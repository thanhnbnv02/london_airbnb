"""The kNN benchmark (D23): the median price of a listing's Comparable Listings."""

from typing import Self

import numpy as np
import pandas as pd

from london_airbnb.comparables import REQUIRED_COLUMNS, find_comparables
from london_airbnb.kinds.base import PriceModel
from london_airbnb.kinds.segment_median_model import SegmentMedian


class ComparableKnn(PriceModel):
    """Predict the median price of the Comparable Listings found in the training rows.

    A listing with none falls back to its segment median. It prices a weekday
    and a weekend the same, so it is a benchmark and cannot win.
    """

    can_win = False

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame | None = None) -> Self:
        self.market = train[[*REQUIRED_COLUMNS, "price"]].reset_index(drop=True)
        self.fallback = SegmentMedian().fit(train)
        return self

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        market_prices = self.market["price"].to_numpy()
        predictions = self.fallback.predict(table)
        for row, positions in enumerate(find_comparables(table, pool=self.market)):
            if len(positions):
                predictions[row] = np.median(market_prices[positions])
        return predictions
