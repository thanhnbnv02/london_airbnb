"""Row-wise, label-free feature transforms on raw Inside Airbnb listing rows.

Every ``engineer_*`` function returns only its new columns, on the input's
index and in its row order, and never mutates the input.
"""

import json
import re

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0
CHARING_CROSS_LAT_LON = (51.5074, -0.1278)
HOST_LISTINGS_CAP = 50
AMENITY_MIN_PREVALENCE = 0.05
AMENITY_MAX_PREVALENCE = 0.90
# Friday and Saturday check-ins carry the weekend premium (Monday is 0).
WEEKEND_CHECKIN_DAYS = (4, 5)

# Keyed by property_type with its "Entire " / "Private room in " / ... prefix removed.
# Anything not listed (boats, huts, castles, bare "Private room") is "other".
PROPERTY_GROUPS = {
    "rental unit": "rental_unit",
    "condo": "condo",
    "home": "house",
    "home/apt": "house",
    "townhouse": "house",
    "bungalow": "house",
    "cottage": "house",
    "villa": "house",
    "vacation home": "house",
    "serviced apartment": "serviced_apartment",
    "aparthotel": "serviced_apartment",
    "hotel": "hotel_like",
    "boutique hotel": "hotel_like",
    "bed and breakfast": "hotel_like",
    "hostel": "hotel_like",
    "guest suite": "guest_suite",
    "guesthouse": "guest_suite",
    "loft": "loft",
}
OTHER_PROPERTY_GROUP = "other"
AMENITY_PREFIX = "amenity__"

_PROPERTY_PREFIX = re.compile(r"^(entire |private room in |room in |shared room in )")
_BATH_PATTERN = re.compile(
    r"^(?P<count>\d+(?:\.\d+)?) (?P<kind>shared |private )?baths?$"
)
# Half-bath spellings carry no count, so they are listed whole: text -> is_shared.
_HALF_BATHS = {"half-bath": False, "private half-bath": False, "shared half-bath": True}


def parse_bathrooms(text: str | float | None) -> tuple[float | None, bool | None]:
    """Return ``(bathroom count, is_shared)`` parsed from ``bathrooms_text``.

    Missing text gives ``(None, None)``. Unrecognised text raises ``ValueError``
    rather than silently becoming missing.
    """
    if text is None or pd.isna(text):
        return None, None
    normalized = str(text).strip().lower()
    if normalized == "no bathroom":
        return 0.0, False
    if normalized in _HALF_BATHS:
        return 0.5, _HALF_BATHS[normalized]
    match = _BATH_PATTERN.match(normalized)
    if match is None:
        raise ValueError(f"unrecognised bathrooms_text: {text!r}")
    return float(match["count"]), match["kind"] == "shared "


def engineer_quote_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Return the Price Quote's stay length, lead time and weekend check-in flag.

    These are training-only nuisance features: at inference they are fixed to
    the Reference Stay. A missing quote date gives missing values, not False.
    """
    checkin = pd.to_datetime(raw["price_quote_checkin_date"])
    checkout = pd.to_datetime(raw["price_quote_checkout_date"])
    scraped = pd.to_datetime(raw["last_scraped"])
    is_weekend = checkin.dt.day_of_week.isin(WEEKEND_CHECKIN_DAYS).astype("boolean")
    return pd.DataFrame(
        {
            "quote_nights": (checkout - checkin).dt.days,
            "lead_days": (checkin - scraped).dt.days,
            "is_weekend_checkin": is_weekend.mask(checkin.isna()),
        },
        index=raw.index,
    )


def engineer_property_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Return the property's size, bathrooms, room type and collapsed property group."""
    bathrooms = raw["bathrooms_text"].map(parse_bathrooms)
    base_type = (
        raw["property_type"].str.lower().str.replace(_PROPERTY_PREFIX, "", regex=True)
    )
    return pd.DataFrame(
        {
            "room_type": raw["room_type"],
            "property_group": base_type.map(PROPERTY_GROUPS).fillna(
                OTHER_PROPERTY_GROUP
            ),
            "accommodates": raw["accommodates"].astype(float),
            "bedrooms": raw["bedrooms"].astype(float),
            "beds": raw["beds"].astype(float),
            "bathrooms": bathrooms.map(lambda parsed: parsed[0]).astype(float),
            "bathroom_shared": bathrooms.map(lambda parsed: parsed[1]).astype(
                "boolean"
            ),
        },
        index=raw.index,
    )


def engineer_location_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Return coordinates, borough and great-circle distance to Charing Cross in km."""
    return pd.DataFrame(
        {
            "latitude": raw["latitude"],
            "longitude": raw["longitude"],
            "borough": raw["neighbourhood_cleansed"],
            "dist_to_centre_km": haversine_km(
                raw["latitude"].to_numpy(float),
                raw["longitude"].to_numpy(float),
                *CHARING_CROSS_LAT_LON,
            ),
        },
        index=raw.index,
    )


def engineer_host_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Return the host's London portfolio size, capped at ``HOST_LISTINGS_CAP``.

    The count includes the listing itself, so a first-time host is 1.
    """
    return pd.DataFrame(
        {
            "host_listings_count": raw["calculated_host_listings_count"].clip(
                upper=HOST_LISTINGS_CAP
            )
        },
        index=raw.index,
    )


def build_amenity_vocab(raw: pd.DataFrame) -> list[str]:
    """Return amenities present in 5–90% of listings, sorted.

    Chosen by prevalence only, never by price, so the choice cannot leak labels.
    Near-universal amenities (Wifi, smoke alarm) carry no signal and are dropped.
    """
    if raw.empty:
        raise ValueError("cannot build an amenity vocabulary from zero listings")
    per_listing = _parse_amenities(raw)
    prevalence = per_listing.explode().value_counts() / len(raw)
    in_band = prevalence.between(AMENITY_MIN_PREVALENCE, AMENITY_MAX_PREVALENCE)
    return sorted(prevalence.loc[in_band].index)


def engineer_amenity_features(raw: pd.DataFrame, vocab: list[str]) -> pd.DataFrame:
    """Return one boolean ``amenity__<slug>`` column per vocabulary amenity."""
    columns = [AMENITY_PREFIX + _slugify(amenity) for amenity in vocab]
    if len(set(columns)) != len(columns):
        raise ValueError("amenity vocabulary has names that collide after slugifying")
    per_listing = _parse_amenities(raw)
    return pd.DataFrame(
        {
            column: per_listing.map(lambda present, amenity=amenity: amenity in present)
            for column, amenity in zip(columns, vocab)
        },
        index=raw.index,
        columns=columns,
    )


def haversine_km(
    lat: np.ndarray,
    lon: np.ndarray,
    other_lat: float | np.ndarray,
    other_lon: float | np.ndarray,
) -> np.ndarray:
    """Return great-circle distances in km between degree coordinates."""
    lat, lon, other_lat, other_lon = map(np.radians, (lat, lon, other_lat, other_lon))
    half_chord = (
        np.sin((other_lat - lat) / 2) ** 2
        + np.cos(lat) * np.cos(other_lat) * np.sin((other_lon - lon) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(half_chord))


def _parse_amenities(raw: pd.DataFrame) -> pd.Series:
    """Return each listing's amenities as a set, parsed from the JSON list column."""
    if raw["amenities"].isna().any():
        raise ValueError("amenities must not be missing; an empty list is '[]'")
    return raw["amenities"].map(lambda text: set(json.loads(text)))


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
