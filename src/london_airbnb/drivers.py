"""Price Drivers: what sets a Listing's modelled rate apart from its Comparable Listings' (D39-D42).

A driver is the listing's SHAP value minus the average SHAP value of its
Comparable Listings, all priced for the same Reference Stay. SHAP values add up
in log(price), so the drivers multiply up to the whole gap between the rates.
They are associations: a driver never says what changing the property would do.
"""

from collections.abc import Callable
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from london_airbnb.features import (
    AMENITY_PREFIX,
    HOST_LISTINGS_CAP,
    OTHER_PROPERTY_GROUP,
)
from london_airbnb.kinds.base import BASE_COLUMN
from london_airbnb.modeling import (
    CATEGORICAL_FEATURES,
    LOCATION_FEATURES,
    QUOTE_NUISANCE_FEATURES,
)

MIN_BASELINE_COMPARABLES = 3
MAX_DRIVERS = 5
# The explanation's text names fewer than the list does, to stay short.
MAX_TEXT_DRIVERS = 3
MIN_DRIVER_PCT = 3.0
LOCATION, BATHROOMS, STAY = "location", "bathrooms", "stay"
# Columns that describe one thing are reported as one driver. The stay is the same on
# both sides of the comparison, so it is never named.
_GROUPS = {
    **dict.fromkeys([*LOCATION_FEATURES, "borough"], LOCATION),
    **dict.fromkeys(["bathrooms", "bathroom_shared"], BATHROOMS),
    **dict.fromkeys(QUOTE_NUISANCE_FEATURES, STAY),
}

PROPERTY_NAMES = {
    "rental_unit": "a rental flat",
    "condo": "a condo",
    "house": "a house",
    "serviced_apartment": "a serviced apartment",
    "hotel_like": "a hotel, hostel or B&B",
    "guest_suite": "a guest suite",
    "loft": "a loft",
    OTHER_PROPERTY_GROUP: "a less common property type",
}
_PETS_ALLOWED = "pets_allowed"
AMENITY_PHRASES = {
    "dishwasher": "a dishwasher",
    "air_conditioning": "air conditioning",
    "lock_on_bedroom_door": "a lock on the bedroom door",
    "wine_glasses": "wine glasses",
    "elevator": "a lift",
    "tv": "a TV",
    "safe": "a safe",
    "microwave": "a microwave",
    "outdoor_furniture": "outdoor furniture",
    "dedicated_workspace": "a dedicated workspace",
    "bathtub": "a bathtub",
    "outdoor_dining_area": "an outdoor dining area",
    "books_and_reading_material": "books and reading material",
    "hot_water_kettle": "a kettle",
    "conditioner": "hair conditioner",
    "iron": "an iron",
    "hair_dryer": "a hair dryer",
    _PETS_ALLOWED: "pets",
    "dining_table": "a dining table",
    "laundromat_nearby": "a launderette nearby",
    "exterior_security_cameras_on_property": "exterior security cameras",
    "portable_fans": "portable fans",
    "crib": "a cot",
    "body_soap": "body soap",
    "extra_pillows_and_blankets": "extra pillows and blankets",
    "dishes_and_silverware": "dishes and cutlery",
    "free_street_parking": "free street parking",
    "dryer": "a tumble dryer",
    "coffee_maker": "a coffee maker",
    "patio_or_balcony": "a patio or balcony",
}


class PriceDriver(BaseModel):
    """One detail that sets the listing's modelled rate apart. An association, not a cause."""

    name: str
    description: str = Field(description="For example 'sleeping 6 guests'.")
    comparison: str | None = Field(
        description="How the Comparable Listings differ on it, when there is a simple answer."
    )
    effect_pct: int = Field(description="Our estimate, in percent. Effects multiply.")
    is_unticked_amenity: bool = Field(
        description="Shown in the list, but never used in the explanation's text."
    )
    is_in_text: bool = Field(
        description="Named in the explanation's text: the largest three that are not unticked."
    )
    note: str | None = Field(
        exclude=True,
        description="For the text: how most Comparable Listings differ on it, if most do.",
    )


class RateComparison(BaseModel):
    """The listing's modelled weekday rate against a baseline, and the drivers of the gap."""

    baseline: Literal["comparables", "london"] = Field(
        description="'london' is the average London listing, used with fewer than 3 comparables."
    )
    baseline_rate: int = Field(
        description="Our estimate for the baseline, in pounds a night. Not an Airbnb price."
    )
    gap_pct: int = Field(description="The listing's rate against the baseline's.")
    drivers: list[PriceDriver] = Field(description="Largest first, at most 5.")
    other_details_pct: int = Field(description="Everything that is not a named driver.")
    text_other_details_pct: int = Field(
        description="Everything the text doesn't name: the other drivers and other_details_pct."
    )


def compare_rate(
    listing: pd.DataFrame,
    comparables: pd.DataFrame,
    contributions: Callable[[pd.DataFrame], pd.DataFrame],
) -> RateComparison:
    """Explain the one-row ``listing``'s rate against its ``comparables``' rates.

    Both frames hold model features already set to the same Reference Stay.
    With fewer than ``MIN_BASELINE_COMPARABLES`` comparables, the baseline is
    the average London listing instead.
    """
    if len(listing) != 1:
        raise ValueError(f"expected one listing to explain, got {len(listing)}")
    effects = contributions(listing).iloc[0]
    base = effects.pop(BASE_COLUMN)
    has_comparables = len(comparables) >= MIN_BASELINE_COMPARABLES
    if has_comparables:
        average = contributions(comparables).mean()
        baseline_log_rate = average.sum()
        effects = effects - average.drop(BASE_COLUMN)
    else:
        baseline_log_rate = base

    by_driver = effects.groupby(_find_driver).sum()
    row = listing.iloc[0]
    can_name = [
        name != STAY
        and abs(_to_pct(effect)) >= MIN_DRIVER_PCT
        and not (has_comparables and _is_same_for_all(name, row, comparables))
        for name, effect in by_driver.items()
    ]
    # Ordered by the percentage shown: in log, 11% lower is a larger effect than 12% higher,
    # which would read as a mistake. The exact effect, then the name, settle ties.
    order = sorted(
        by_driver.index[can_name],
        key=lambda name: (
            -abs(round(_to_pct(by_driver[name]))),
            -abs(by_driver[name]),
            name,
        ),
    )
    named = by_driver[order[:MAX_DRIVERS]]
    is_unticked = np.array(
        [name.startswith(AMENITY_PREFIX) and not row[name] for name in named.index],
        dtype=bool,
    )
    other = by_driver.sum() - named.sum()
    is_in_text = ~is_unticked & (np.cumsum(~is_unticked) <= MAX_TEXT_DRIVERS)
    text_other = by_driver.sum() - named[is_in_text].sum()
    return RateComparison(
        baseline="comparables" if has_comparables else "london",
        baseline_rate=round(np.exp(baseline_log_rate)),
        gap_pct=round(_to_pct(by_driver.sum())),
        drivers=[
            PriceDriver(
                name=name.removeprefix(AMENITY_PREFIX),
                description=_describe(name, row),
                comparison=(
                    _describe_comparables(name, row, comparables)
                    if has_comparables
                    else None
                ),
                effect_pct=round(_to_pct(effect)),
                is_unticked_amenity=unticked,
                is_in_text=in_text,
                note=(
                    _write_note(name, row, comparables)
                    if has_comparables and not unticked
                    else None
                ),
            )
            for (name, effect), unticked, in_text in zip(
                named.items(), is_unticked, is_in_text
            )
        ],
        other_details_pct=round(_to_pct(other)),
        text_other_details_pct=round(_to_pct(text_other)),
    )


def _find_driver(feature_name: str) -> str:
    """Return the driver a preprocessed feature belongs to.

    For example ``numeric__latitude`` -> ``location``, and
    ``categorical__property_group_house`` -> ``property_group``.
    """
    block, _, name = feature_name.partition("__")
    if block == "categorical":
        name = next(
            column for column in CATEGORICAL_FEATURES if name.startswith(f"{column}_")
        )
    return _GROUPS.get(name, name)


def _to_pct(log_effect: float) -> float:
    return 100 * np.expm1(log_effect)


def _is_same_for_all(name: str, row: pd.Series, comparables: pd.DataFrame) -> bool:
    """Return whether no comparable is known to differ from the listing on this driver."""
    if name == LOCATION:
        return False
    columns = ["bathrooms", "bathroom_shared"] if name == BATHROOMS else [name]
    return all(
        (comparables[column].dropna() == row[column]).all() for column in columns
    )


def _describe(name: str, row: pd.Series) -> str:
    """Return the listing's value as a phrase that fits after "such as"."""
    if name.startswith(AMENITY_PREFIX):
        amenity = name.removeprefix(AMENITY_PREFIX)
        verb = "allowing" if amenity == _PETS_ALLOWED else "having"
        return f"{'' if row[name] else 'not '}{verb} {AMENITY_PHRASES[amenity]}"
    if name == LOCATION:
        return f"its location in {row['borough']}"
    if name == BATHROOMS:
        # A private room is compared with rooms that share theirs, so "1 bathroom" would
        # hide the difference. An entire home never shares its bathroom.
        is_room = row["room_type"] == "Private room"
        kind = "private bathroom" if is_room else "bathroom"
        if row["bathroom_shared"]:
            kind = "shared bathroom"
        return f"having {_count(row['bathrooms'], kind)}"
    if name == "accommodates":
        return f"sleeping {_count(row[name], 'guest')}"
    if name == "bedrooms":
        return (
            "being a studio"
            if row[name] == 0
            else f"having {_count(row[name], 'bedroom')}"
        )
    if name == "beds":
        return f"having {_count(row[name], 'bed')}"
    if name == "host_listings_count":
        return f"having a host with {_format_host_count(row[name])} London listing" + (
            "" if row[name] == 1 else "s"
        )
    if name == "room_type":
        is_home = row[name] == "Entire home/apt"
        return "being an entire home" if is_home else "being a private room"
    if name == "property_group":
        return f"being {PROPERTY_NAMES[row[name]]}"
    raise ValueError(f"no description for driver {name!r}")


def _describe_comparables(
    name: str, row: pd.Series, comparables: pd.DataFrame
) -> str | None:
    """Return how the Comparable Listings compare on this driver."""
    total = len(comparables)
    if name.startswith(AMENITY_PREFIX):
        return f"{comparables[name].sum()} of the {total} comparables list it"
    if name == LOCATION:
        return None
    if name == BATHROOMS:
        n_shared = int(comparables["bathroom_shared"].sum())
        shared = f", shared in {n_shared} of the {total}" if n_shared else ""
        return f"the comparables have {_format_span(comparables['bathrooms'])}{shared}"
    if name == "accommodates":
        return f"the comparables sleep {_format_span(comparables[name])}"
    if name in ("bedrooms", "beds"):
        return f"the comparables have {_format_span(comparables[name])}"
    if name == "host_listings_count":
        low, high = comparables[name].min(), comparables[name].max()
        span = _format_host_count(low)
        if high > low:
            span += f" to {_format_host_count(high)}"
        return f"the comparables' hosts have {span}"
    if name == "property_group":
        n_same = int((comparables[name] == row[name]).sum())
        return f"{n_same} of the {total} comparables are the same type"
    raise ValueError(f"no comparison for driver {name!r}")


def _write_note(name: str, row: pd.Series, comparables: pd.DataFrame) -> str | None:
    """Return how more than half of the Comparable Listings differ, with the exact count.

    A smaller share gives no note: "some also have a dishwasher" explains nothing.
    Unknown values count as not differing.
    """
    if name == LOCATION:
        return None
    if name.startswith(AMENITY_PREFIX):
        amenity = name.removeprefix(AMENITY_PREFIX)
        verb = "allow" if amenity == _PETS_ALLOWED else "list"
        has_it = f"{verb} {AMENITY_PHRASES[amenity]}"
        differs = {f"don't {has_it}": ~comparables[name].astype(bool)}
        if not comparables[name].any():
            return f"None of the {len(comparables)} comparable listings {has_it}."
    elif name == "property_group":
        differs = {"are a different property type": comparables[name] != row[name]}
    else:
        more, fewer = {
            "accommodates": ("sleep more guests", "sleep fewer guests"),
            "bedrooms": ("have more bedrooms", "have fewer bedrooms"),
            "beds": ("have more beds", "have fewer beds"),
            "bathrooms": ("have more bathrooms", "have fewer bathrooms"),
            "host_listings_count": (
                "have a host with more London listings",
                "have a host with fewer London listings",
            ),
        }[name]
        differs = {
            more: comparables[name] > row[name],
            fewer: comparables[name] < row[name],
        }
        if name == BATHROOMS:
            is_shared = comparables["bathroom_shared"].fillna(row["bathroom_shared"])
            kind = "a private" if row["bathroom_shared"] else "a shared"
            # Sharing comes first: it says more than the number of bathrooms.
            differs = {
                f"have {kind} bathroom": is_shared != row["bathroom_shared"],
                **differs,
            }
    total = len(comparables)
    for difference, is_different in differs.items():
        n_different = int(is_different.sum())
        if n_different == total:
            return f"All {total} comparable listings {difference}."
        if n_different > total / 2:
            return f"{n_different} of the {total} comparable listings {difference}."
    return None


def _count(value: float, noun: str) -> str:
    if value == 0:
        return f"no {noun}"
    return f"{value:g} {noun}{'' if value == 1 else 's'}"


def _format_span(values: pd.Series) -> str:
    low, high = values.min(), values.max()
    return f"{low:g}" if low == high else f"{low:g} to {high:g}"


def _format_host_count(count: float) -> str:
    """Return the count, which the pipeline caps at ``HOST_LISTINGS_CAP``."""
    return f"{count:g}" + (" or more" if count >= HOST_LISTINGS_CAP else "")
