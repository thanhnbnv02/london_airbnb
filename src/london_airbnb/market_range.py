"""The Market Range: the span that 8 in 10 Listings like this one are expected to ask within (D32, D33).

A rate is multiplied by how far real prices fell below and above the model's
predictions on similar listings. ``calibrate.py`` measures those multipliers
and saves them as ``ranges.json`` next to the model.
"""

import numpy as np

from london_airbnb.comparables import MIN_COMPARABLES

RANGES_FILE = "ranges.json"
RANGE_QUANTILES = (0.1, 0.9)
LOW_CONFIDENCE_BEDROOMS = 6
HIGH_RATE_GBP = 500.0
LOW_CONFIDENCE, HIGH_RATE, ORDINARY = "low_confidence", "high_rate", "ordinary"
RANGE_GROUPS = (LOW_CONFIDENCE, HIGH_RATE, ORDINARY)


def is_low_confidence(
    n_comparables: int | np.ndarray, bedrooms: float | np.ndarray
) -> bool | np.ndarray:
    """Flag listings with too few Comparable Listings, or too many bedrooms, to price reliably."""
    return (n_comparables < MIN_COMPARABLES) | (bedrooms >= LOW_CONFIDENCE_BEDROOMS)


def assign_range_group(rates: np.ndarray, is_low: bool | np.ndarray) -> np.ndarray:
    """Return the group whose multipliers apply to each rate.

    ``is_low`` is one flag per rate, or a single flag for all of them.
    """
    return np.where(
        is_low, LOW_CONFIDENCE, np.where(rates >= HIGH_RATE_GBP, HIGH_RATE, ORDINARY)
    )


def measure_multipliers(
    error_ratios: np.ndarray, groups: np.ndarray
) -> dict[str, list[float]]:
    """Return each group's ``[low, high]`` quantiles of real price / predicted price."""
    missing = sorted(set(RANGE_GROUPS) - set(groups))
    if missing:
        raise ValueError(f"no listings to measure these range groups on: {missing}")
    return {
        group: np.quantile(error_ratios[groups == group], RANGE_QUANTILES).tolist()
        for group in RANGE_GROUPS
    }


def compute_ranges(
    rates: np.ndarray, groups: np.ndarray, multipliers: dict[str, list[float]]
) -> np.ndarray:
    """Return one ``(low, high)`` row in pounds per rate."""
    return rates[:, None] * np.array([multipliers[group] for group in groups])
