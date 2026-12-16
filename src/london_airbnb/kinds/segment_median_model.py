"""The baseline to beat (D8): the median price of a listing's segment."""

from typing import Self

import numpy as np
import pandas as pd

from london_airbnb.kinds.base import PriceModel

# Finest first: a listing whose segment was not seen in training falls back to the next.
SEGMENT_LEVELS = [["room_type", "borough", "bedrooms"], ["room_type", "bedrooms"]]


class SegmentMedian(PriceModel):
    """Predict the median price by room type × borough × bedrooms.

    Unseen segments fall back to room type × bedrooms, then to the global median.
    """

    can_win = False

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame | None = None) -> Self:
        self.global_median = float(train["price"].median())
        self.segment_medians = [
            train.groupby(columns)["price"].median().rename("segment_price")
            for columns in SEGMENT_LEVELS
        ]
        return self

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        predictions = pd.Series(np.nan, index=table.index)
        for columns, medians in zip(SEGMENT_LEVELS, self.segment_medians):
            predictions = predictions.fillna(
                table[columns].join(medians, on=columns)["segment_price"]
            )
        return predictions.fillna(self.global_median).to_numpy(copy=True)
