"""Choose the training population and remove Blocking Prices (Rule B).

Rule B runs once on the whole population, before any train/test split. It
decides which rows are valid labels and never creates a model feature.
"""

import numpy as np
import pandas as pd

from london_airbnb.comparables import MIN_COMPARABLES
from london_airbnb.features import engineer_quote_features

POPULATION_ROOM_TYPES = ("Entire home/apt", "Private room")
# Stays of 28+ nights use monthly pricing: a different product.
MONTHLY_STAY_NIGHTS = 28
MIN_PRICE_GBP = 20.0
MAX_COMPARABLE_RATIO = 5.0


def select_population(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep Entire home/apt and Private room listings with a Price Quote for under 28 nights."""
    quote_nights = engineer_quote_features(raw)["quote_nights"]
    keep = (
        raw["room_type"].isin(POPULATION_ROOM_TYPES)
        & raw["price_quote_price_per_night"].notna()
        & (quote_nights < MONTHLY_STAY_NIGHTS)
    )
    return raw.loc[keep]


def flag_label_validity(
    prices: pd.Series, comparables: list[np.ndarray]
) -> pd.DataFrame:
    """Return ``comparable_ratio``, ``label_unverified`` and ``is_valid_label`` per row.

    ``comparables[i]`` holds the positions in ``prices`` of row i's Comparable
    Listings. A price is invalid (a Blocking Price or placeholder) when it is
    under £20, or more than 5x above or below its comparables' median price.
    A row with fewer than ``MIN_COMPARABLES`` comparables cannot be checked:
    it is kept with ``label_unverified`` set, subject only to the £20 floor.
    """
    if len(comparables) != len(prices):
        raise ValueError(
            f"got {len(comparables)} comparable lists for {len(prices)} prices"
        )
    values = prices.to_numpy(float)
    comparable_median = np.array(
        [
            np.median(values[positions]) if len(positions) else np.nan
            for positions in comparables
        ]
    )
    ratio = values / comparable_median
    is_unverified = np.array(
        [len(positions) < MIN_COMPARABLES for positions in comparables]
    )
    is_in_band = (ratio <= MAX_COMPARABLE_RATIO) & (ratio >= 1 / MAX_COMPARABLE_RATIO)
    return pd.DataFrame(
        {
            "comparable_ratio": ratio,
            "label_unverified": is_unverified,
            "is_valid_label": (values >= MIN_PRICE_GBP) & (is_unverified | is_in_band),
        },
        index=prices.index,
    )
