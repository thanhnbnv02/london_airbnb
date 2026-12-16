"""Score Market Rate predictions against Price Quotes, in pounds."""

import numpy as np
import pandas as pd

HIT_TOLERANCE = 0.2
# Roughly the quartiles of the modelling table's prices, with the luxury tail split off:
# errors above £500 are several times larger and would hide in a single top band.
PRICE_BAND_EDGES = [0, 100, 175, 280, 500, np.inf]
PRICE_BAND_LABELS = ["under £100", "£100–175", "£175–280", "£280–500", "£500+"]
# Quotes this close to the Reference Stay (2 nights, 14 days ahead) stand in for it.
REFERENCE_STAY_LEAD_RANGE = (7, 21)
BOOTSTRAP_DRAWS = 2_000


def is_within_tolerance(prices: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """Mask the predictions within ±20% of the price, boundaries included."""
    prices, predictions = _validate_pair(prices, predictions)
    return np.abs(predictions - prices) <= HIT_TOLERANCE * prices


def score_predictions(prices: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    """Return the share within ±20%, the MdAPE (both in percent), and the mean and median error in pounds.

    The median error is descriptive only. It was added after the models were
    compared, so it must not be used to choose between them.
    """
    prices, predictions = _validate_pair(prices, predictions)
    errors = np.abs(predictions - prices)
    return {
        "within_20_pct": float(100 * is_within_tolerance(prices, predictions).mean()),
        "mdape_pct": float(100 * np.median(errors / prices)),
        "mae_gbp": float(errors.mean()),
        "median_error_gbp": float(np.median(errors)),
    }


def mean_absolute_log_error(prices: np.ndarray, predictions: np.ndarray) -> float:
    """Return the mean absolute error of log(price), the tuning objective."""
    prices, predictions = _validate_pair(prices, predictions)
    return float(np.abs(np.log(predictions) - np.log(prices)).mean())


def assign_price_band(prices: pd.Series) -> pd.Series:
    """Return each price's band. A price on an edge belongs to the higher band."""
    return pd.cut(prices, PRICE_BAND_EDGES, labels=PRICE_BAND_LABELS, right=False)


def is_near_reference_stay(table: pd.DataFrame) -> pd.Series:
    """Mask the rows whose real quote is for 2 nights, 7 to 21 days ahead."""
    return table["quote_nights"].eq(2) & table["lead_days"].between(
        *REFERENCE_STAY_LEAD_RANGE
    )


def bootstrap_hit_gap(
    is_hit: np.ndarray,
    is_other_hit: np.ndarray,
    host_ids: np.ndarray,
    *,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return ``(gap, low, high)``: how many more points within ±20% the first model has.

    Both models are scored on the same rows, so the gap is paired. Hosts are
    resampled, not rows, because one host's listings are near-copies of each
    other. ``low`` and ``high`` bound the 95% interval.
    """
    is_hit, is_other_hit = np.asarray(is_hit), np.asarray(is_other_hit)
    if not len(is_hit) == len(is_other_hit) == len(host_ids) or len(is_hit) == 0:
        raise ValueError("hits and host_ids must be non-empty and the same length")
    host_codes, _ = pd.factorize(np.asarray(host_ids))
    gap_per_host = np.bincount(host_codes, is_hit.astype(float) - is_other_hit)
    rows_per_host = np.bincount(host_codes)
    n_hosts = len(rows_per_host)

    rng = np.random.default_rng(seed)
    gaps = np.empty(n_draws)
    for draw in range(n_draws):
        hosts = rng.integers(0, n_hosts, n_hosts)
        gaps[draw] = gap_per_host[hosts].sum() / rows_per_host[hosts].sum()
    low, high = np.percentile(gaps, [2.5, 97.5])
    gap = gap_per_host.sum() / rows_per_host.sum()
    return float(100 * gap), float(100 * low), float(100 * high)


def _validate_pair(
    prices: np.ndarray, predictions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    prices, predictions = np.asarray(prices, float), np.asarray(predictions, float)
    if prices.shape != predictions.shape or prices.size == 0:
        raise ValueError(
            f"need matching, non-empty prices and predictions, "
            f"got {prices.shape} and {predictions.shape}"
        )
    if not (np.isfinite(prices).all() and (prices > 0).all()):
        raise ValueError("prices must be finite and positive")
    if not (np.isfinite(predictions).all() and (predictions > 0).all()):
        raise ValueError("predictions must be finite and positive")
    return prices, predictions
