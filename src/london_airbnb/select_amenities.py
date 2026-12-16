"""Rank amenities by how much the winning model relies on them (D25).

Run ``python -m london_airbnb.select_amenities <kind>`` (``make amenities``).
The printed top 30 is a proposal: it was reviewed by hand, and the approved list
is ``FORM_AMENITIES`` in :mod:`london_airbnb.form`.
"""

import argparse

import numpy as np
import pandas as pd
import shap

from london_airbnb.compare import load_units
from london_airbnb.evaluate import bootstrap_hit_gap, is_within_tolerance
from london_airbnb.features import AMENITY_PREFIX
from london_airbnb.form import N_FORM_AMENITIES, keep_amenities
from london_airbnb.kinds import KINDS, get_kind
from london_airbnb.kinds.base import LogPriceModel
from london_airbnb.pipeline import MODEL_TABLE_PATH
from london_airbnb.splits import N_OUTER_FOLDS, make_host_folds, split_holdout

SHAP_SAMPLE_ROWS = 4_000


def measure_amenity_reliance(model: LogPriceModel, rows: pd.DataFrame) -> pd.Series:
    """Return each amenity's mean absolute SHAP value, in log(price), over ``rows``."""
    names = model.preprocessor.get_feature_names_out()
    values = shap.TreeExplainer(model.regressor).shap_values(model.transform(rows))
    reliance = pd.Series(np.abs(values).mean(axis=0), index=names)
    block = "amenities__"
    reliance = reliance[reliance.index.str.startswith(block + AMENITY_PREFIX)]
    return reliance.rename(index=lambda name: name.removeprefix(block))


def main() -> None:
    """Print the proposed amenities and what cutting the form to them costs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "kind", choices=[kind for kind in KINDS if get_kind(kind).can_win]
    )
    kind = parser.parse_args().kind
    table = pd.read_parquet(MODEL_TABLE_PATH)
    predictions, units = load_units(table)
    dev, _ = split_holdout(table)
    model_class = get_kind(kind)

    reliance, reduced = {}, np.empty(len(dev))
    for fold, (train_rows, test_rows) in enumerate(make_host_folds(dev, N_OUTER_FOLDS)):
        train, params = dev.iloc[train_rows], units[kind][fold]["params"]
        model = model_class(params).fit(train)
        reliance[fold] = measure_amenity_reliance(
            model, train.sample(SHAP_SAMPLE_ROWS, random_state=fold)
        )
        # Each fold is cut to its own top 30, so its test rows play no part in the choice.
        top = reliance[fold].nlargest(N_FORM_AMENITIES).index.tolist()
        small_model = model_class(params).fit(keep_amenities(train, top))
        reduced[test_rows] = small_model.predict(
            keep_amenities(dev.iloc[test_rows], top)
        )

    by_fold = pd.DataFrame(reliance)
    ranks = by_fold.rank(ascending=False)
    proposal = pd.DataFrame(
        {
            "mean_rank": ranks.mean(axis=1),
            "folds_in_top_30": (ranks <= N_FORM_AMENITIES).sum(axis=1),
            "mean_abs_shap": by_fold.mean(axis=1),
            "share_of_listings_pct": 100 * dev[by_fold.index].mean(),
        }
    ).sort_values("mean_rank")
    print(proposal.head(N_FORM_AMENITIES + 10).round(3).to_string())

    is_verified = ~dev["label_unverified"].to_numpy()
    prices = dev["price"].to_numpy()
    gap, low, high = bootstrap_hit_gap(
        is_within_tolerance(prices, reduced)[is_verified],
        is_within_tolerance(prices, predictions[kind]["prediction"])[is_verified],
        dev["host_id"].to_numpy()[is_verified],
    )
    print(
        f"\ntop {N_FORM_AMENITIES} instead of all {len(by_fold)} amenities: "
        f"{gap:+.2f} points within ±20% (95% interval {low:+.2f} to {high:+.2f})"
    )


if __name__ == "__main__":
    main()
