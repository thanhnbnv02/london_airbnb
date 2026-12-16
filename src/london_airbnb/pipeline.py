"""Build model features and the modelling table from raw Inside Airbnb listings.

:func:`build_features` is the single raw-frame entry point. It returns a
feature-only frame with the input's index and row order.
:func:`build_model_table` runs the whole cleaning pipeline and writes
``listings_model.parquet``.
"""

import hashlib
import json
import logging
from pathlib import Path

import pandas as pd

from london_airbnb.cleaning import flag_label_validity, select_population
from london_airbnb.comparables import find_comparables
from london_airbnb.features import (
    build_amenity_vocab,
    engineer_amenity_features,
    engineer_host_features,
    engineer_location_features,
    engineer_property_features,
    engineer_quote_features,
)

logger = logging.getLogger(__name__)

REQUIRED_RAW_COLUMNS = [
    "id",
    "room_type",
    "property_type",
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms_text",
    "amenities",
    "latitude",
    "longitude",
    "neighbourhood_cleansed",
    "calculated_host_listings_count",
    "price_quote_checkin_date",
    "price_quote_checkout_date",
    "last_scraped",
]
MODEL_TABLE_FILE = "listings_model.parquet"
MODEL_TABLE_PATH = Path("data/processed") / MODEL_TABLE_FILE
AMENITY_VOCAB_FILE = "amenity_vocab.json"


def hash_table(table: pd.DataFrame) -> str:
    """Return a short hash of the table's columns, values and row order."""
    digest = hashlib.sha256("|".join(table.columns).encode())
    digest.update(pd.util.hash_pandas_object(table, index=False).to_numpy().tobytes())
    return digest.hexdigest()[:12]


def build_features(raw: pd.DataFrame, amenity_vocab: list[str]) -> pd.DataFrame:
    """Return every model feature for the raw listing rows.

    The output has no labels or Listing Performance columns. The input is not
    mutated, and the output keeps its index and row order.
    """
    if not isinstance(raw, pd.DataFrame):
        raise TypeError("raw must be a pandas DataFrame")
    missing = sorted(set(REQUIRED_RAW_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(f"missing required raw columns: {missing}")
    if raw["id"].isna().any() or raw["id"].duplicated().any():
        raise ValueError("id values must be present and unique")
    return pd.concat(
        [
            engineer_property_features(raw),
            engineer_location_features(raw),
            engineer_host_features(raw),
            engineer_quote_features(raw),
            engineer_amenity_features(raw, amenity_vocab),
        ],
        axis=1,
    )


def build_model_table(raw_path: Path, out_dir: Path) -> pd.DataFrame:
    """Build the modelling table from raw listings, write it to ``out_dir`` and return it.

    Steps: select the population, engineer features, then drop Blocking Prices
    with Rule B. The table holds the features plus ``id``, ``host_id`` (the CV
    group key, not a feature), ``price`` (the target) and ``label_unverified``.
    The amenity vocabulary is written next to it, for use at inference.
    """
    raw = pd.read_csv(raw_path, low_memory=False)
    logger.info("raw listings: %d", len(raw))
    population = select_population(raw)
    logger.info(
        "population (Entire/Private, priced, <28-night quote): %d", len(population)
    )

    amenity_vocab = build_amenity_vocab(population)
    table = pd.concat(
        [
            population[["id", "host_id"]],
            build_features(population, amenity_vocab),
            population["price_quote_price_per_night"].rename("price"),
        ],
        axis=1,
    ).reset_index(drop=True)

    validity = flag_label_validity(table["price"], find_comparables(table))
    logger.info(
        "Rule B: dropped %d blocking or invalid prices, %d rows kept as label_unverified",
        (~validity["is_valid_label"]).sum(),
        (validity["is_valid_label"] & validity["label_unverified"]).sum(),
    )
    table = (
        table.assign(label_unverified=validity["label_unverified"])
        .loc[validity["is_valid_label"]]
        .reset_index(drop=True)
    )
    logger.info("model table: %d rows, %d columns", *table.shape)

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_dir / MODEL_TABLE_FILE, index=False)
    (out_dir / AMENITY_VOCAB_FILE).write_text(
        json.dumps(amenity_vocab, indent=1) + "\n"
    )
    return table
