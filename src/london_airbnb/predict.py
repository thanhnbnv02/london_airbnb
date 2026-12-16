"""Price a Prospective Host's Listing: a weekday and a weekend Market Rate, each with its Market Range.

:func:`load_served_model` reads the saved files once, and :func:`predict` prices one listing.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

import httpx
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from london_airbnb.cleaning import POPULATION_ROOM_TYPES
from london_airbnb.comparables import REQUIRED_COLUMNS, find_comparables
from london_airbnb.features import (
    AMENITY_PREFIX,
    CHARING_CROSS_LAT_LON,
    HOST_LISTINGS_CAP,
    OTHER_PROPERTY_GROUP,
    PROPERTY_GROUPS,
    haversine_km,
)
from london_airbnb.form import FORM_AMENITIES
from london_airbnb.geocoding import Location, geocode_postcode
from london_airbnb.kinds.base import (
    CARD_FILE,
    MODELS_DIR,
    PriceModel,
    hash_model,
    load_model,
)
from london_airbnb.market_range import (
    RANGES_FILE,
    assign_range_group,
    compute_ranges,
    is_low_confidence,
)
from london_airbnb.modeling import set_reference_stay
from london_airbnb.pipeline import MODEL_TABLE_PATH, hash_table

AMENITY_NAMES = tuple(column.removeprefix(AMENITY_PREFIX) for column in FORM_AMENITIES)
PROPERTY_GROUP_NAMES = (*dict.fromkeys(PROPERTY_GROUPS.values()), OTHER_PROPERTY_GROUP)
# Real ids are positive, so a new listing never matches a listing or host in the market.
NEW_LISTING_ID = -1


class ListingInput(BaseModel):
    """What a Prospective Host enters. Every field is required (D35)."""

    model_config = ConfigDict(extra="forbid")

    postcode: str = Field(min_length=1, max_length=10)
    room_type: Literal[*POPULATION_ROOM_TYPES]
    property_group: Literal[*PROPERTY_GROUP_NAMES]
    accommodates: int = Field(ge=1, le=16, description="Maximum number of guests.")
    bedrooms: int = Field(ge=0, le=10, description="0 for a studio.")
    beds: int = Field(ge=1, le=20)
    bathrooms: float = Field(ge=0, le=10, multiple_of=0.5)
    bathroom_shared: bool
    host_listings_count: int = Field(
        ge=1, description="London listings the host manages, including this one."
    )
    amenities: Annotated[
        list[Literal[*AMENITY_NAMES]],
        Field(description="The ticked Form Amenities. An empty list means none."),
    ]

    @model_validator(mode="after")
    def reject_shared_bathroom_in_entire_home(self) -> Self:
        """Reject a combination the model has never seen."""
        if self.room_type == "Entire home/apt" and self.bathroom_shared:
            raise ValueError("an entire home cannot have a shared bathroom")
        return self


class StayRate(BaseModel):
    """The Market Rate and Market Range of one Reference Stay, in whole pounds a night."""

    rate: int
    low: int = Field(description="About 1 in 10 similar listings ask less than this.")
    high: int = Field(description="About 1 in 10 similar listings ask more than this.")


class ListingRates(BaseModel):
    """The priced listing."""

    weekday: StayRate
    weekend: StayRate
    is_low_confidence: bool = Field(
        description="Fewer than 5 Comparable Listings, or 6+ bedrooms."
    )
    n_comparables: int = Field(description="Comparable Listings found, at most 8.")
    borough: str
    model_version: str


@dataclass(frozen=True)
class ServedModel:
    """The saved model and everything needed to price a listing with it."""

    model: PriceModel
    version: str
    multipliers: dict[str, list[float]]
    market: pd.DataFrame
    """Every listing a new one can be compared with."""


def load_served_model(
    models_dir: Path = MODELS_DIR, table_path: Path = MODEL_TABLE_PATH
) -> ServedModel:
    """Load the one carded model, its ranges and its market, refusing files that don't belong together."""
    cards = sorted(models_dir.glob(f"*/{CARD_FILE}"))
    if len(cards) != 1:
        raise ValueError(f"expected one model card in {models_dir}, found {len(cards)}")
    model_dir = cards[0].parent
    card = json.loads(cards[0].read_text())
    ranges = json.loads((model_dir / RANGES_FILE).read_text())
    table = pd.read_parquet(table_path)

    version = hash_model(card["kind"], model_dir)
    if version != card["model_version"]:
        raise ValueError(f"model file is {version}, card says {card['model_version']}")
    if ranges["model_version"] != version:
        raise ValueError(
            f"ranges were measured for {ranges['model_version']}, not {version}; "
            f"run make ranges KIND={card['kind']}"
        )
    if hash_table(table) != card["table_hash"]:
        raise ValueError(f"{table_path} is not the table {version} was trained on")
    if card["form_amenities"] != FORM_AMENITIES:
        raise ValueError(f"FORM_AMENITIES changed since {version} was trained")
    return ServedModel(
        model=load_model(model_dir),
        version=version,
        multipliers=ranges["multipliers"],
        market=table[REQUIRED_COLUMNS],
    )


def predict(
    listing: ListingInput, served: ServedModel, client: httpx.Client
) -> ListingRates:
    """Look up the listing's postcode and price it."""
    return rate_listing(listing, geocode_postcode(listing.postcode, client), served)


def rate_listing(
    listing: ListingInput, location: Location, served: ServedModel
) -> ListingRates:
    """Price a listing at a known location for a weekday and a weekend Reference Stay."""
    if location.borough not in set(served.market["borough"]):
        raise ValueError(f"the model has no borough called {location.borough!r}")
    row = _build_row(listing, location)
    stays = pd.concat(
        [set_reference_stay(row, is_weekend=is_weekend) for is_weekend in (False, True)]
    )
    rates = served.model.predict(stays)
    n_comparables = len(find_comparables(row, served.market)[0])
    is_low = bool(is_low_confidence(n_comparables, listing.bedrooms))
    ranges = compute_ranges(
        rates, assign_range_group(rates, is_low), served.multipliers
    )
    weekday, weekend = (
        StayRate(rate=round(rate), low=round(low), high=round(high))
        for rate, (low, high) in zip(rates, ranges)
    )
    return ListingRates(
        weekday=weekday,
        weekend=weekend,
        is_low_confidence=is_low,
        n_comparables=n_comparables,
        borough=location.borough,
        model_version=served.version,
    )


def _build_row(listing: ListingInput, location: Location) -> pd.DataFrame:
    """Return the listing as one modelling-table row, without the quote features."""
    distance_km = haversine_km(
        np.array([location.latitude]),
        np.array([location.longitude]),
        *CHARING_CROSS_LAT_LON,
    )
    property_fields = listing.model_dump(
        exclude={"postcode", "host_listings_count", "amenities"}
    )
    return pd.DataFrame(
        {
            **property_fields,
            "id": NEW_LISTING_ID,
            "host_id": NEW_LISTING_ID,
            "latitude": location.latitude,
            "longitude": location.longitude,
            "borough": location.borough,
            "dist_to_centre_km": distance_km,
            "host_listings_count": min(listing.host_listings_count, HOST_LISTINGS_CAP),
            **{
                AMENITY_PREFIX + name: name in listing.amenities
                for name in AMENITY_NAMES
            },
        }
    )
