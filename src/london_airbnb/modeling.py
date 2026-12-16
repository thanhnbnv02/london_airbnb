"""Model input contract: approved columns, leak guard and fold-fitted preprocessing."""

from typing import Literal

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from london_airbnb.features import AMENITY_PREFIX

# The target, every Price Quote field, revenue (computed from price) and
# Listing Performance: outcomes a Prospective Host cannot know before listing.
LEAKAGE_COLUMNS = frozenset(
    {
        "price",
        "price_quote_checkin_date",
        "price_quote_checkout_date",
        "price_quote_total_price",
        "price_quote_price_per_night",
        "price_quote_raw",
        "comparable_ratio",
        "estimated_revenue_l365d",
        "estimated_occupancy_l365d",
        "number_of_reviews",
        "number_of_reviews_ltm",
        "number_of_reviews_l30d",
        "number_of_reviews_ly",
        "first_review",
        "last_review",
        "reviews_per_month",
        "review_scores_rating",
        "review_scores_accuracy",
        "review_scores_cleanliness",
        "review_scores_checkin",
        "review_scores_communication",
        "review_scores_location",
        "review_scores_value",
        "has_availability",
        "availability_30",
        "availability_60",
        "availability_90",
        "availability_365",
        "availability_eoy",
        "host_is_superhost",
    }
)

PROPERTY_FEATURES = ["accommodates", "bedrooms", "beds", "bathrooms", "bathroom_shared"]
LOCATION_FEATURES = ["latitude", "longitude", "dist_to_centre_km"]
HOST_FEATURES = ["host_listings_count"]
# Training-only: fixed to the Reference Stay at inference.
QUOTE_NUISANCE_FEATURES = ["quote_nights", "lead_days", "is_weekend_checkin"]
REFERENCE_STAY_NIGHTS = 2
REFERENCE_STAY_LEAD_DAYS = 14
NUMERIC_FEATURES = [
    *PROPERTY_FEATURES,
    *LOCATION_FEATURES,
    *HOST_FEATURES,
    *QUOTE_NUISANCE_FEATURES,
]
CATEGORICAL_FEATURES = ["room_type", "property_group", "borough"]
MODEL_FEATURE_COLUMNS = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
ALLOWED_FEATURE_COLUMNS = frozenset(MODEL_FEATURE_COLUMNS)


def assert_no_leak(frame: pd.DataFrame) -> None:
    """Reject leakage columns and any column outside the feature allowlist.

    Amenity flag columns (``amenity__*``) are allowed: their set depends on the
    amenity vocabulary, which is chosen without labels.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    leaked = sorted(set(frame.columns) & LEAKAGE_COLUMNS)
    if leaked:
        raise ValueError(f"leakage columns are not allowed in model features: {leaked}")
    unapproved = sorted(
        column
        for column in frame.columns
        if column not in ALLOWED_FEATURE_COLUMNS
        and not column.startswith(AMENITY_PREFIX)
    )
    if unapproved:
        raise ValueError(f"unapproved model feature columns: {unapproved}")


def model_frame(table: pd.DataFrame) -> pd.DataFrame:
    """Select the approved model columns from ``table`` and enforce the no-leak contract.

    Numeric and amenity columns become float32, with missing values as NaN.
    """
    missing = [column for column in MODEL_FEATURE_COLUMNS if column not in table]
    if missing:
        raise ValueError(f"missing model feature columns: {missing}")
    amenity_columns = [
        column for column in table.columns if column.startswith(AMENITY_PREFIX)
    ]
    numeric_columns = [*NUMERIC_FEATURES, *amenity_columns]
    frame = table.loc[:, [*MODEL_FEATURE_COLUMNS, *amenity_columns]].copy()
    assert_no_leak(frame)
    frame[numeric_columns] = frame[numeric_columns].astype("Float32").astype("float32")
    return frame


def set_reference_stay(table: pd.DataFrame, *, is_weekend: bool) -> pd.DataFrame:
    """Return ``table`` with every quote feature set to the Reference Stay."""
    return table.assign(
        quote_nights=REFERENCE_STAY_NIGHTS,
        lead_days=REFERENCE_STAY_LEAD_DAYS,
        is_weekend_checkin=is_weekend,
    )


def make_preprocessor(
    model: Literal["linear", "tree"], *, category_min_frequency: int = 20
) -> ColumnTransformer:
    """Build unfitted preprocessing for a linear/distance model or a tree model.

    Fit it on the training fold only. Tree models handle NaN natively, so their
    numeric columns pass through. Linear and distance-based models cannot, so
    their numeric block is median-imputed with missing-value indicators, then
    scaled. Categoricals are one-hot encoded for both, so SHAP can be summed
    back to the source column.
    """
    if model not in {"linear", "tree"}:
        raise ValueError(f"model must be 'linear' or 'tree', got {model!r}")
    if category_min_frequency < 1:
        raise ValueError("category_min_frequency must be a positive integer")

    numeric = (
        Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]
        )
        if model == "linear"
        else "passthrough"
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            (
                "amenities",
                "passthrough",
                make_column_selector(pattern=f"^{AMENITY_PREFIX}"),
            ),
            (
                "categorical",
                OneHotEncoder(
                    min_frequency=category_min_frequency,
                    handle_unknown="infrequent_if_exist",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
