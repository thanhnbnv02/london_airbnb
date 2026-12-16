"""Measure the Market Range multipliers of the saved model on dev (D32).

Run ``python -m london_airbnb.calibrate <kind>`` (``make ranges``). It refits the
saved model's setup on the 5 outer dev folds, so every error comes from a host the
model had not seen, and writes ``models/<kind>/ranges.json``. The holdout is not used.
"""

import argparse
import json
import logging
import time
from typing import Any

import numpy as np
import pandas as pd

from london_airbnb.comparables import find_comparables
from london_airbnb.form import apply_form
from london_airbnb.kinds import KINDS, get_kind
from london_airbnb.kinds.base import CARD_FILE, MODELS_DIR
from london_airbnb.market_range import (
    RANGE_GROUPS,
    RANGES_FILE,
    assign_range_group,
    compute_ranges,
    is_low_confidence,
    measure_multipliers,
)
from london_airbnb.pipeline import MODEL_TABLE_PATH, hash_table
from london_airbnb.splits import N_OUTER_FOLDS, make_host_folds, split_holdout

logger = logging.getLogger(__name__)


def calibrate(table: pd.DataFrame, card: dict[str, Any]) -> dict[str, Any]:
    """Return the range multipliers for the model described by ``card``, and their coverage.

    Coverage is the share of real prices inside the range, with each fold scored
    by multipliers measured on the other folds. Unverified Labels are included:
    they are 251 of the 415 low-confidence dev listings, and in no other group.
    """
    if hash_table(table) != card["table_hash"]:
        raise ValueError("the model was trained on another modelling table")
    dev, _ = split_holdout(table)
    on_form = apply_form(dev, card["form_amenities"])
    predictions = np.empty(len(dev))
    fold_of_row = np.empty(len(dev), dtype=int)
    for fold, (train_rows, test_rows) in enumerate(make_host_folds(dev, N_OUTER_FOLDS)):
        started = time.perf_counter()
        model = get_kind(card["kind"])(card["params"]).fit(on_form.iloc[train_rows])
        predictions[test_rows] = model.predict(on_form.iloc[test_rows])
        fold_of_row[test_rows] = fold
        logger.info(
            "fold %d/%d: %d rows, %.1f s",
            fold + 1,
            N_OUTER_FOLDS,
            len(test_rows),
            time.perf_counter() - started,
        )

    # The whole table is the market a served listing is compared with.
    n_comparables = np.array([len(found) for found in find_comparables(dev, table)])
    groups = assign_range_group(
        predictions, is_low_confidence(n_comparables, dev["bedrooms"].to_numpy())
    )
    prices = dev["price"].to_numpy()
    error_ratios = prices / predictions

    is_inside = np.empty(len(dev), dtype=bool)
    for fold in range(N_OUTER_FOLDS):
        is_test = fold_of_row == fold
        ranges = compute_ranges(
            predictions[is_test],
            groups[is_test],
            measure_multipliers(error_ratios[~is_test], groups[~is_test]),
        )
        is_inside[is_test] = (prices[is_test] >= ranges[:, 0]) & (
            prices[is_test] <= ranges[:, 1]
        )
    return {
        "model_version": card["model_version"],
        "table_hash": card["table_hash"],
        "multipliers": measure_multipliers(error_ratios, groups),
        "rows": {group: int((groups == group).sum()) for group in RANGE_GROUPS},
        "coverage_pct": {
            group: float(100 * is_inside[groups == group].mean())
            for group in RANGE_GROUPS
        },
    }


def main() -> None:
    """Measure and save the ranges of one saved model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=KINDS, help="kind of the model in models/")
    model_dir = MODELS_DIR / parser.parse_args().kind
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    card = json.loads((model_dir / CARD_FILE).read_text())
    ranges = calibrate(pd.read_parquet(MODEL_TABLE_PATH), card)
    text = json.dumps(ranges, indent=2)
    (model_dir / RANGES_FILE).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
