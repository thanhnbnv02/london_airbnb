"""Price a Prospective Host's Listing: a weekday and a weekend Market Rate, each with its Market Range.

The evidence for the rate comes with it: the Price Drivers and the Comparable Listings.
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
from london_airbnb.comparables import MIN_COMPARABLES, find_comparables
from london_airbnb.drivers import RateComparison, compare_rate
from london_airbnb.features import (
    AMENITY_PREFIX,
    CHARING_CROSS_LAT_LON,
    HOST_LISTINGS_CAP,
    OTHER_PROPERTY_GROUP,
    PROPERTY_GROUPS,
    haversine_km,
)
from london_airbnb.form import FORM_AMENITIES, apply_form
from london_airbnb.geocoding import Location, geocode_postcode
from london_airbnb.kinds.base import (
    CARD_FILE,
    MODELS_DIR,
    PriceModel,
    hash_model,
    load_model,
)
from london_airbnb.market_range import (
    LOW_CONFIDENCE_BEDROOMS,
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
# When data/raw/listings.csv.gz was scraped (18 to 23 September 2026).
PRICE_MONTH = "September 2026"
DISTANCE_STEP_M = 50
Postcode = Annotated[str, Field(min_length=1, max_length=10)]


class ListingInput(BaseModel):
    """What a Prospective Host enters. Every field is required (D35)."""

    model_config = ConfigDict(extra="forbid")

    postcode: Postcode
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


class ComparableListing(BaseModel):
    """One Comparable Listing as evidence: facts from Airbnb, with nothing that identifies it (D44)."""

    airbnb_price: int = Field(
        description="The nightly price Airbnb returned for this stay. Not our estimate."
    )
    airbnb_price_note: str = Field(
        description="Where the price comes from and which stay it is for. Show it with the price."
    )
    distance_m: int = Field(
        description="Rounded to 50 m: Airbnb's map points are not exact."
    )
    room_type: str
    property_group: str
    bedrooms: int
    accommodates: int


class ListingRates(BaseModel):
    """The priced listing and the evidence for its rate."""

    weekday: StayRate
    weekend: StayRate
    is_low_confidence: bool = Field(
        description="Fewer than 5 Comparable Listings, or 6+ bedrooms."
    )
    low_confidence_reason: str | None
    n_comparables: int = Field(description="Comparable Listings found, at most 8.")
    comparables: list[ComparableListing] = Field(description="Nearest first.")
    comparison: RateComparison = Field(
        description="What sets the weekday rate apart from the comparables' modelled rates."
    )
    borough: str
    model_version: str


@dataclass(frozen=True)
class ServedModel:
    """The saved model and everything needed to price a listing with it."""

    model: PriceModel
    version: str
    multipliers: dict[str, list[float]]
    market: pd.DataFrame
    """Every listing a new one can be compared with: its price, stay and model features."""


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
        market=apply_form(table).drop(columns="label_unverified"),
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
    row = build_row(listing, location)
    weekday_row, weekend_row = (
        set_reference_stay(row, is_weekend=is_weekend) for is_weekend in (False, True)
    )
    rates = served.model.predict(pd.concat([weekday_row, weekend_row]))
    comparables = served.market.iloc[find_comparables(row, served.market)[0]]
    n_comparables = len(comparables)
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
        low_confidence_reason=_explain_low_confidence(n_comparables, listing.bedrooms),
        n_comparables=n_comparables,
        comparables=_describe_comparables(comparables, location),
        comparison=compare_rate(
            weekday_row,
            set_reference_stay(comparables, is_weekend=False),
            served.model.contributions,
        ),
        borough=location.borough,
        model_version=served.version,
    )


def _explain_low_confidence(n_comparables: int, bedrooms: int) -> str | None:
    """Return why the rate is Low Confidence, or None when it isn't (D33)."""
    if n_comparables == 0:
        return "We found no comparable listings"
    if n_comparables < MIN_COMPARABLES:
        noun = "listing" if n_comparables == 1 else "listings"
        return f"We found only {n_comparables} comparable {noun}"
    if bedrooms >= LOW_CONFIDENCE_BEDROOMS:
        return (
            f"Our estimates are less reliable for homes with {LOW_CONFIDENCE_BEDROOMS} "
            "or more bedrooms"
        )
    return None


def _describe_comparables(
    comparables: pd.DataFrame, location: Location
) -> list[ComparableListing]:
    """Return the Comparable Listings as evidence, in their order."""
    distances_m = 1000 * haversine_km(
        comparables["latitude"].to_numpy(float),
        comparables["longitude"].to_numpy(float),
        location.latitude,
        location.longitude,
    )
    return [
        ComparableListing(
            airbnb_price=round(row.price),
            airbnb_price_note=_describe_quote(
                int(row.quote_nights), bool(row.is_weekend_checkin), int(row.lead_days)
            ),
            distance_m=DISTANCE_STEP_M * round(distance_m / DISTANCE_STEP_M),
            room_type=row.room_type,
            property_group=row.property_group,
            bedrooms=int(row.bedrooms),
            accommodates=int(row.accommodates),
        )
        for row, distance_m in zip(comparables.itertuples(), distances_m)
    ]


def _describe_quote(nights: int, is_weekend: bool, lead_days: int) -> str:
    """Return the source of a Price Quote and the stay it was for (D43)."""
    nights_text = f"{nights} night" + ("" if nights == 1 else "s")
    checkin = "weekend" if is_weekend else "weekday"
    if lead_days <= 0:
        booked = "the same day"
    else:
        booked = f"{lead_days} day{'' if lead_days == 1 else 's'} ahead"
    return (
        f"Airbnb's price in {PRICE_MONTH} for {nights_text}, "
        f"{checkin} check-in, booked {booked}"
    )


def build_row(listing: ListingInput, location: Location) -> pd.DataFrame:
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
