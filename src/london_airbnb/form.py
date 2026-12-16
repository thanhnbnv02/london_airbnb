"""The Form Amenities: the 30 amenities a Prospective Host can tick (D25, D29).

They are the amenities the winning model relies on most, ranked by SHAP and
then reviewed by hand. They are not the most common ones.
"""

import pandas as pd

from london_airbnb.features import AMENITY_PREFIX

N_FORM_AMENITIES = 30
_SINGLE_AMENITIES = [
    "dishwasher",
    "air_conditioning",
    "lock_on_bedroom_door",
    "wine_glasses",
    "elevator",
    "tv",
    "safe",
    "microwave",
    "outdoor_furniture",
    "dedicated_workspace",
    "bathtub",
    "outdoor_dining_area",
    "books_and_reading_material",
    "hot_water_kettle",
    "conditioner",
    "iron",
    "hair_dryer",
    "pets_allowed",
    "dining_table",
    "laundromat_nearby",
    "exterior_security_cameras_on_property",
    "portable_fans",
    "crib",
    "body_soap",
    "extra_pillows_and_blankets",
    "dishes_and_silverware",
    "free_street_parking",
]
# Airbnb has two labels for each of these, and no listing carries both.
_MERGED_AMENITIES = {
    "dryer": ["dryer", "free_dryer_in_unit"],
    "coffee_maker": ["coffee_maker", "coffee_maker_nespresso"],
    "patio_or_balcony": ["patio_or_balcony", "private_patio_or_balcony"],
}
FORM_AMENITIES: dict[str, list[str]] = {
    AMENITY_PREFIX + name: [AMENITY_PREFIX + source for source in sources]
    for name, sources in (
        {name: [name] for name in _SINGLE_AMENITIES} | _MERGED_AMENITIES
    ).items()
}
"""Each checkbox's model column, and the modelling-table columns it stands for."""


def apply_form(
    table: pd.DataFrame, form: dict[str, list[str]] = FORM_AMENITIES
) -> pd.DataFrame:
    """Return ``table`` with its amenity columns replaced by the form's.

    A form column is true when any amenity it stands for is. Amenities that are
    not on the form are dropped, and every other column is kept.
    """
    sources = [column for columns in form.values() for column in columns]
    missing = sorted(set(sources) - set(table.columns))
    if missing:
        raise ValueError(f"unknown amenity columns: {missing}")
    ticked = pd.DataFrame(
        {column: table[columns].any(axis=1) for column, columns in form.items()},
    )
    other_columns = [
        column for column in table.columns if not column.startswith(AMENITY_PREFIX)
    ]
    return pd.concat([table[other_columns], ticked], axis=1)


def keep_amenities(table: pd.DataFrame, amenities: list[str]) -> pd.DataFrame:
    """Return ``table`` with only the given ``amenity__*`` columns, and every other column."""
    return apply_form(table, {column: [column] for column in amenities})
