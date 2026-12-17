"""Write the numbers behind the website's "How it works" and "Our methodology" pages.

Run ``python -m london_airbnb.web_figures`` (``make web-figures``) after retraining the
model or changing the cleaning. It writes ``example.json``, ``figures.json`` and
``boroughs.json``. They hold summaries only, plus the same facts about the example's
Comparable Listings that the API shows any host.

The holdout is never scored here: its results are read from the model card, and every
other accuracy figure comes from saved out-of-fold predictions on dev.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from london_airbnb.cleaning import (
    MAX_COMPARABLE_RATIO,
    MIN_PRICE_GBP,
    POPULATION_ROOM_TYPES,
    flag_label_validity,
    select_population,
)
from london_airbnb.comparables import find_comparables
from london_airbnb.compare import load_units, rank_models
from london_airbnb.drivers import find_driver
from london_airbnb.evaluate import assign_price_band, is_within_tolerance
from london_airbnb.features import (
    engineer_location_features,
    engineer_property_features,
)
from london_airbnb.geocoding import Location
from london_airbnb.kinds.base import BASE_COLUMN, CARD_FILE, MODELS_DIR
from london_airbnb.market_range import RANGES_FILE
from london_airbnb.modeling import set_reference_stay
from london_airbnb.pipeline import MODEL_TABLE_PATH
from london_airbnb.predict import (
    ListingInput,
    ServedModel,
    build_row,
    load_served_model,
    rate_listing,
)
from london_airbnb.splits import N_INNER_FOLDS, N_OUTER_FOLDS, split_holdout
from london_airbnb.tune import N_TRIALS
from london_airbnb.web_data import WEB_DATA_DIR

logger = logging.getLogger(__name__)

RAW_LISTINGS_PATH = Path("data/raw/listings.csv.gz")
RAW_BOROUGHS_PATH = Path("data/raw/neighbourhoods.geojson")
SERVED_KIND = "lightgbm"

# An invented flat at a public landmark, so that no real home is the example (D67).
EXAMPLE_LISTING = ListingInput(
    postcode="SW2 5BZ",
    room_type="Entire home/apt",
    property_group="rental_unit",
    accommodates=2,
    bedrooms=1,
    beds=1,
    bathrooms=1,
    bathroom_shared=False,
    host_listings_count=1,
    amenities=[
        "tv",
        "hair_dryer",
        "iron",
        "dishes_and_silverware",
        "hot_water_kettle",
        "microwave",
        "dedicated_workspace",
        "dining_table",
        "wine_glasses",
        "dishwasher",
        "patio_or_balcony",
    ],
)
# What postcodes.io returns for the postcode of Brixton Windmill.
EXAMPLE_LOCATION = Location(51.454519, -0.122465, "Lambeth")

# Results that were measured once, by probes or on the holdout, and are not recomputed here.
RECORDED = {
    # docs/02-model-comparison-plan.md, "Holdout"
    "holdout_interval_pct": [49.8, 52.9],
    "holdout_baseline_within_20_pct": 40.7,
    # docs/01-cleaning-features-plan.md, D5
    "same_host_twin_pct": 39,
    # docs/02-model-comparison-plan.md, "Known limits"
    "twin_pairs": 2980,
    "twins_within_20_pct": 74,
    "twins_mean_gap_gbp": 32,
    # docs/04-explanation-plan.md, "Low-confidence wording": listings with 5+ comparables, on dev
    "within_20_pct_by_size": {"under_6_bedrooms": 52.4, "6_or_more_bedrooms": 37.9},
    # docs/04-explanation-plan.md, D39: share of 2,000 dev listings with this driver among the named ones
    "driver_share_pct": {
        "Room type": {"london": 100, "comparables": 0},
        "Bedrooms": {"london": 98, "comparables": 53},
        "Guests": {"london": 89, "comparables": 67},
        "Location": {"london": 87, "comparables": 29},
        "Bathrooms": {"london": 69, "comparables": 64},
        "Dishwasher": {"london": 30, "comparables": 55},
    },
    # docs/02-model-comparison-plan.md, "What the Form Amenities cost"
    "all_amenities_within_20_pct": 52.3,
    "form_amenities_within_20_pct": 51.7,
    # docs/03-serving-plan.md, D32: coverage of low-confidence listings; the target is 80%
    "quantile_model_coverage_pct": 66,
    # docs/04-explanation-plan.md, D43: comparables' median within ±20% of the real price
    "restated_prices_within_20_pct": 46.2,
    "real_quotes_within_20_pct": 44.7,
    # docs/adr/0001: listings dropped by a London-wide price-per-guest rule
    "price_per_guest_rule_dropped": 741,
}
# Bars of the ratio chart, evenly spaced in log, eight to each factor of 5. Rule B's limits are bar
# edges, and a price exactly 5 times its comparables' median is kept, so it falls below that edge.
RATIO_EDGES = [
    0,
    *(
        np.nextafter(MAX_COMPARABLE_RATIO, np.inf) if step == 8 else 5.0 ** (step / 8)
        for step in range(-12, 13)
    ),
    np.inf,
]
MAP_WIDTH = 800
MAP_TOLERANCE = 0.7


def build_example(served: ServedModel) -> dict[str, Any]:
    """Return the example listing, what the API says about it, and how its drivers arise."""
    rates = rate_listing(EXAMPLE_LISTING, EXAMPLE_LOCATION, served)
    return {
        "listing": EXAMPLE_LISTING.model_dump(),
        "rates": rates.model_dump(),
        "effects": _measure_effects(served),
    }


def _measure_effects(served: ServedModel) -> list[dict[str, Any]]:
    """Return each named driver's SHAP effect for the example and, on average, its comparables.

    In percent against the average London listing. Their ratio is the Price Driver.
    """
    row = build_row(EXAMPLE_LISTING, EXAMPLE_LOCATION)
    comparables = served.market.iloc[find_comparables(row, served.market)[0]]
    effects = {
        name: served.model.contributions(set_reference_stay(frame, is_weekend=False))
        .drop(columns=BASE_COLUMN)
        .mean()
        .groupby(find_driver)
        .sum()
        for name, frame in (("listing", row), ("comparables", comparables))
    }
    named = rate_listing(EXAMPLE_LISTING, EXAMPLE_LOCATION, served).comparison.drivers
    names = {
        key: f"amenity__{key}" if f"amenity__{key}" in effects["listing"] else key
        for key in (driver.name for driver in named)
    }
    return [
        {
            "description": driver.description,
            "effect_pct": driver.effect_pct,
            **{
                f"{side}_pct": round(100 * np.expm1(values[names[driver.name]]), 1)
                for side, values in effects.items()
            },
        }
        for driver in named
    ]


def build_figures(raw: pd.DataFrame, table: pd.DataFrame) -> dict[str, Any]:
    """Return every number of the methodology page, from the raw listings and the model table."""
    model_dir = MODELS_DIR / SERVED_KIND
    card = json.loads((model_dir / CARD_FILE).read_text())
    ranges = json.loads((model_dir / RANGES_FILE).read_text())
    dev, holdout = split_holdout(table)
    frames, units = load_units(table)
    predictions = {
        kind: frame["prediction"].to_numpy() for kind, frame in frames.items()
    }
    predict_ms = {
        kind: float(np.mean([unit["predict_ms_per_listing"] for unit in folds]))
        for kind, folds in units.items()
    }
    return {
        **_describe_cleaning(raw, table),
        "borough_medians": _measure_borough_medians(table),
        "split": {
            "dev": _count_hosts(dev),
            "holdout": _count_hosts(holdout),
            "outer_folds": N_OUTER_FOLDS,
            "inner_folds": N_INNER_FOLDS,
            "trials": N_TRIALS,
        },
        "leaderboard": _list_scores(rank_models(dev, predictions, predict_ms)),
        **_measure_errors(dev, predictions[SERVED_KIND]),
        "holdout": card["holdout"],
        "model_version": card["model_version"],
        "ranges": {key: ranges[key] for key in ("multipliers", "rows", "coverage_pct")},
        "recorded": RECORDED,
    }


def _describe_cleaning(raw: pd.DataFrame, table: pd.DataFrame) -> dict[str, Any]:
    """Return the funnel from raw listings to the model table, and what Rule B removed."""
    is_room_type = raw["room_type"].isin(POPULATION_ROOM_TYPES)
    is_priced = raw["price_quote_price_per_night"].notna()
    population = select_population(raw)
    listings = pd.concat(
        [
            population[["id", "host_id"]],
            engineer_property_features(population),
            engineer_location_features(population),
            population["price_quote_price_per_night"].rename("price"),
        ],
        axis=1,
    ).reset_index(drop=True)
    comparables = find_comparables(listings)
    validity = flag_label_validity(listings["price"], comparables)
    ratios = validity["comparable_ratio"]
    is_dropped = ~validity["is_valid_label"]
    if (~is_dropped).sum() != len(table):
        raise ValueError(
            f"cleaning keeps {(~is_dropped).sum()} listings, the model table has {len(table)}; "
            "run make model-table"
        )
    is_too_high = is_dropped & (ratios > MAX_COMPARABLE_RATIO)
    dearest = listings["price"][is_too_high].idxmax()
    checked = ratios[~validity["label_unverified"]]
    counts = pd.cut(checked, RATIO_EDGES, right=False).value_counts(sort=False)
    return {
        "funnel": {
            "raw": len(raw),
            "room_type": int(is_room_type.sum()),
            "priced": int((is_room_type & is_priced).sum()),
            "population": len(population),
            "table": len(table),
            "too_high": int(is_too_high.sum()),
            # Too low against its comparables, under the floor, or both.
            "too_low": int((is_dropped & ~is_too_high).sum()),
            "unverified": int(table["label_unverified"].sum()),
        },
        "price_floor": MIN_PRICE_GBP,
        "ratio_limit": MAX_COMPARABLE_RATIO,
        "blocking_example": {
            "room_type": listings["room_type"][dearest],
            "price": round(listings["price"][dearest]),
            "comparables": sorted(
                round(price) for price in listings["price"].iloc[comparables[dearest]]
            ),
            "ratio": round(ratios[dearest]),
        },
        "ratio_histogram": [
            {
                "low": interval.left,
                "high": None if np.isinf(interval.right) else interval.right,
                "listings": int(count),
            }
            for interval, count in counts.items()
        ],
    }


def _measure_borough_medians(table: pd.DataFrame) -> list[dict[str, Any]]:
    """Return the median price of 1-bedroom entire homes per borough, so like is compared with like."""
    is_one_bed = (table["room_type"] == "Entire home/apt") & (table["bedrooms"] == 1)
    return [
        {
            "borough": borough,
            "median": round(prices.median()),
            "listings": len(prices),
        }
        for borough, prices in table[is_one_bed].groupby("borough")["price"]
    ]


def _count_hosts(listings: pd.DataFrame) -> dict[str, int]:
    return {"listings": len(listings), "hosts": int(listings["host_id"].nunique())}


def _list_scores(scores: pd.DataFrame) -> list[dict[str, Any]]:
    columns = ["within_20_pct", "mdape_pct", "mae_gbp", "gap", "gap_low", "gap_high"]
    return [
        {"kind": kind, "status": row["status"]}
        | {column: round(float(row[column]), 1) for column in columns}
        for kind, row in scores.iterrows()
    ]


def _measure_errors(dev: pd.DataFrame, predictions: np.ndarray) -> dict[str, Any]:
    """Return the winner's out-of-fold errors by real price, and its bias by real and by predicted price."""
    is_verified = ~dev["label_unverified"].to_numpy()
    verified = pd.DataFrame(
        {"price": dev["price"], "predicted": predictions},
    )[is_verified]
    verified = verified.assign(
        error=(verified["predicted"] - verified["price"]).abs(),
        is_hit=is_within_tolerance(verified["price"], verified["predicted"]),
        ratio=verified["predicted"] / verified["price"],
    )
    by_real, by_predicted = (
        verified.groupby(assign_price_band(verified[column]), observed=False)
        for column in ("price", "predicted")
    )
    return {
        "price_bands": [
            {
                "label": label,
                "listings": len(band),
                "mae_gbp": round(band["error"].mean(), 1),
                "within_20_pct": round(100 * band["is_hit"].mean(), 1),
            }
            for label, band in by_real
        ],
        # Median estimate against the real price, in percent: 0 is no bias.
        "bias_pct": {
            name: [
                {
                    "label": label,
                    "listings": len(band),
                    "bias_pct": round(100 * (band["ratio"].median() - 1), 1)
                    + 0.0,  # no -0.0
                }
                for label, band in bands
            ]
            for name, bands in (("real", by_real), ("predicted", by_predicted))
        },
    }


def build_boroughs(geojson: dict[str, Any]) -> dict[str, Any]:
    """Return the borough outlines as SVG paths, simplified for a map ``MAP_WIDTH`` units wide."""
    rings = [
        (feature["properties"]["neighbourhood"], np.array(ring, dtype=float)[:, :2])
        for feature in geojson["features"]
        for polygon in feature["geometry"]["coordinates"]
        for ring in polygon
    ]
    points = np.concatenate([ring for _, ring in rings])
    west, south = points.min(axis=0)
    east, north = points.max(axis=0)
    # A degree of longitude is shorter than one of latitude, by the cosine of the latitude.
    shrink = np.cos(np.radians((south + north) / 2))
    scale = MAP_WIDTH / ((east - west) * shrink)

    def project(lon_lat: np.ndarray) -> np.ndarray:
        x = (lon_lat[:, 0] - west) * shrink * scale
        return np.column_stack([x, (north - lon_lat[:, 1]) * scale])

    paths: dict[str, str] = {}
    for borough, ring in rings:
        outline = _simplify(project(ring))
        path = "M" + "L".join(f"{x:.0f} {y:.0f}" for x, y in outline) + "Z"
        paths[borough] = paths.get(borough, "") + path
    example = project(
        np.array([[EXAMPLE_LOCATION.longitude, EXAMPLE_LOCATION.latitude]])
    )[0]
    return {
        "width": MAP_WIDTH,
        "height": int(np.ceil((north - south) * scale)),
        "example": [round(float(value)) for value in example],
        "boroughs": [{"name": name, "path": path} for name, path in paths.items()],
    }


def _simplify(points: np.ndarray) -> np.ndarray:
    """Return the outline without the points that bend it by less than ``MAP_TOLERANCE`` (Douglas-Peucker)."""
    keep = {0, len(points) - 1}
    spans = [(0, len(points) - 1)]
    while spans:
        start, end = spans.pop()
        if end - start < 2:
            continue
        inner, chord = (
            points[start + 1 : end] - points[start],
            points[end] - points[start],
        )
        length = np.hypot(*chord)
        if length:
            offsets = np.abs(chord[0] * inner[:, 1] - chord[1] * inner[:, 0]) / length
        else:
            offsets = np.hypot(inner[:, 0], inner[:, 1])
        farthest = start + 1 + int(offsets.argmax())
        if offsets.max() > MAP_TOLERANCE:
            keep.add(farthest)
            spans += [(start, farthest), (farthest, end)]
    return points[sorted(keep)]


def main() -> None:
    """Write the three files."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    started = time.perf_counter()
    raw = pd.read_csv(RAW_LISTINGS_PATH, low_memory=False)
    files = {
        "example.json": build_example(load_served_model()),
        "boroughs.json": build_boroughs(json.loads(RAW_BOROUGHS_PATH.read_text())),
        "figures.json": build_figures(raw, pd.read_parquet(MODEL_TABLE_PATH)),
    }
    for name, content in files.items():
        path = WEB_DATA_DIR / name
        path.write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n")
        logger.info("wrote %s, %d bytes", path, path.stat().st_size)
    logger.info("done in %.0f s", time.perf_counter() - started)


if __name__ == "__main__":
    main()
