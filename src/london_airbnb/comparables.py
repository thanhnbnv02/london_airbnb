"""Find Comparable Listings: the one definition shared by label cleaning, the kNN model and explanations.

A Comparable Listing of a listing has the same room type, bedrooms within ±1,
guests within ±2 and a different host. The nearest ``MAX_COMPARABLES`` within
``RADIUS_KM`` are taken, at most one per host. When fewer than ``MIN_COMPARABLES`` are that close,
the search widens to candidates in the same borough (or within the radius).
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from london_airbnb.features import EARTH_RADIUS_KM, haversine_km

MAX_COMPARABLES = 8
MIN_COMPARABLES = 5
RADIUS_KM = 2.0
BEDROOM_WINDOW = 1
GUEST_WINDOW = 2
_INITIAL_K = 64
REQUIRED_COLUMNS = [
    "id",
    "host_id",
    "room_type",
    "bedrooms",
    "accommodates",
    "latitude",
    "longitude",
    "borough",
]


def find_comparables(frame: pd.DataFrame) -> list[np.ndarray]:
    """Return, for each row of ``frame``, the positions of its Comparable Listings, nearest first.

    Positions index into ``frame`` (use ``frame.iloc``). Distance ties are broken
    by listing ``id``, so the result does not depend on row order. A row with
    missing bedrooms or guests has no comparables.
    """
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"missing columns for comparables: {missing}")
    if frame["id"].isna().any() or frame["id"].duplicated().any():
        raise ValueError("id values must be present and unique")

    listing = _ListingArrays(frame)
    comparables = [np.empty(0, dtype=np.intp) for _ in range(len(frame))]
    for (room_type, bedrooms), query_positions in _group_positions(listing):
        pool = np.flatnonzero(
            (listing.room_type == room_type)
            & (np.abs(listing.bedrooms - bedrooms) <= BEDROOM_WINDOW)
        )
        tree = BallTree(listing.radians[pool], metric="haversine")
        for position in query_positions:
            comparables[position] = _find_for_listing(position, pool, tree, listing)
    return comparables


class _ListingArrays:
    """Column arrays of the frame, extracted once for fast per-listing lookups."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self.ids = frame["id"].to_numpy()
        self.host = frame["host_id"].to_numpy()
        self.room_type = frame["room_type"].to_numpy()
        self.bedrooms = frame["bedrooms"].to_numpy(float)
        self.guests = frame["accommodates"].to_numpy(float)
        self.borough = frame["borough"].to_numpy()
        self.lat = frame["latitude"].to_numpy(float)
        self.lon = frame["longitude"].to_numpy(float)
        self.radians = np.radians(np.column_stack([self.lat, self.lon]))


def _group_positions(
    listing: _ListingArrays,
) -> list[tuple[tuple[str, float], np.ndarray]]:
    """Group row positions by (room type, bedrooms), skipping rows that can have no comparables."""
    has_size = ~np.isnan(listing.bedrooms) & ~np.isnan(listing.guests)
    keys = pd.DataFrame({"room_type": listing.room_type, "bedrooms": listing.bedrooms})
    groups = keys[has_size].groupby(["room_type", "bedrooms"]).indices
    return [
        (key, keys.index[has_size][positions].to_numpy())
        for key, positions in groups.items()
    ]


def _is_comparable(
    position: int, candidates: np.ndarray, listing: _ListingArrays
) -> np.ndarray:
    """Mask the candidates (already same room type and bedrooms ±1) that are comparable."""
    return (
        np.abs(listing.guests[candidates] - listing.guests[position]) <= GUEST_WINDOW
    ) & (listing.host[candidates] != listing.host[position])


def _nearest(
    candidates: np.ndarray, distances: np.ndarray, listing: _ListingArrays
) -> tuple[np.ndarray, np.ndarray]:
    """Return up to ``MAX_COMPARABLES`` candidates from distinct hosts, by distance then id.

    One listing per host, so a single operator's many listings (for example a
    block of Blocking Prices) cannot dominate a neighbourhood's comparables.
    """
    order = np.lexsort((listing.ids[candidates], distances))
    ordered, ordered_distances = candidates[order], distances[order]
    _, first_per_host = np.unique(listing.host[ordered], return_index=True)
    keep = np.sort(first_per_host)[:MAX_COMPARABLES]
    return ordered[keep], ordered_distances[keep]


def _find_for_listing(
    position: int, pool: np.ndarray, tree: BallTree, listing: _ListingArrays
) -> np.ndarray:
    nearby, _ = _comparables_within_radius(position, pool, tree, listing)
    if len(nearby) >= MIN_COMPARABLES:
        return nearby

    # Too few nearby: widen to the same borough (keeping any nearby ones).
    candidates = pool[_is_comparable(position, pool, listing)]
    distances = haversine_km(
        listing.lat[candidates],
        listing.lon[candidates],
        listing.lat[position],
        listing.lon[position],
    )
    in_reach = (listing.borough[candidates] == listing.borough[position]) | (
        distances <= RADIUS_KM
    )
    return _nearest(candidates[in_reach], distances[in_reach], listing)[0]


def _comparables_within_radius(
    position: int, pool: np.ndarray, tree: BallTree, listing: _ListingArrays
) -> tuple[np.ndarray, np.ndarray]:
    """Return the nearest comparables (distinct hosts) within the radius, with distances.

    Queries the k nearest pool members, doubling k until either the search has
    passed the radius or ``MAX_COMPARABLES`` are found and the k-th queried
    point is strictly farther than the last of them, so no tie is cut off.
    """
    k = min(_INITIAL_K, len(pool))
    while True:
        radian_distances, indices = tree.query(
            listing.radians[position : position + 1], k=k
        )
        candidates = pool[indices[0]]
        distances = radian_distances[0] * EARTH_RADIUS_KM
        keep = _is_comparable(position, candidates, listing) & (distances <= RADIUS_KM)
        nearest, nearest_distances = _nearest(
            candidates[keep], distances[keep], listing
        )
        searched_all = k == len(pool) or distances[-1] > RADIUS_KM
        is_full = (
            len(nearest) == MAX_COMPARABLES and distances[-1] > nearest_distances[-1]
        )
        if searched_all or is_full:
            return nearest, nearest_distances
        k = min(2 * k, len(pool))
