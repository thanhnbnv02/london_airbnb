"""Compare every tuned model on the same out-of-fold rows and name the winner (D21).

Run ``python -m london_airbnb.compare`` (``make compare``) once every unit of
:mod:`london_airbnb.tune` has finished. It prints the scores of all models and
writes the same tables to ``docs/model-comparison.md``.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from london_airbnb.evaluate import (
    assign_price_band,
    bootstrap_hit_gap,
    is_near_reference_stay,
    is_within_tolerance,
    score_predictions,
)
from london_airbnb.kinds import BASELINE_KIND, KINDS, get_kind
from london_airbnb.kinds.base import CARD_FILE, MODELS_DIR
from london_airbnb.pipeline import MODEL_TABLE_PATH, hash_table
from london_airbnb.splits import N_OUTER_FOLDS, make_host_folds, split_holdout
from london_airbnb.tune import N_TRIALS, TUNING_DIR

REPORT_PATH = Path("docs/model-comparison.md")


def load_units(
    table: pd.DataFrame, *, n_trials: int = N_TRIALS, tuning_dir: Path = TUNING_DIR
) -> tuple[dict[str, pd.DataFrame], dict[str, list[dict]]]:
    """Return every kind's out-of-fold predictions (in dev row order) and its fold records.

    Raises ``ValueError`` listing each unit that is missing, was tuned on
    another modelling table or used fewer trials.
    """
    table_hash = hash_table(table)
    dev, _ = split_holdout(table)
    problems, predictions, units = [], {}, {}
    for kind in KINDS:
        frames, units[kind] = [], []
        for fold in range(N_OUTER_FOLDS):
            unit_path = tuning_dir / kind / f"fold{fold}.json"
            if not unit_path.exists():
                problems.append(f"{kind} fold {fold}: not finished")
                continue
            unit = json.loads(unit_path.read_text())
            if unit["table_hash"] != table_hash:
                problems.append(f"{kind} fold {fold}: tuned on another model table")
            elif unit["n_trials"] < n_trials:
                problems.append(f"{kind} fold {fold}: only {unit['n_trials']} trials")
            units[kind].append(unit)
            frames.append(pd.read_parquet(unit_path.with_suffix(".parquet")))
        if frames:
            predictions[kind] = pd.concat(frames).set_index("id")
    if problems:
        raise ValueError("cannot compare yet:\n  " + "\n  ".join(problems))
    # .loc raises if any dev listing has no prediction.
    return {
        kind: frame.loc[dev["id"]].reset_index(drop=True)
        for kind, frame in predictions.items()
    }, units


def rank_models(
    dev: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    predict_ms: dict[str, float],
) -> pd.DataFrame:
    """Score every model on ``dev``'s verified rows, best first, and mark the winner.

    The leader is the eligible model with the highest share within ±20%. Models
    whose paired interval against it includes 0 are tied with it, and the tie
    goes to the lower MdAPE, then the faster model. If the pick does not beat
    the baseline, no model wins.
    """
    is_verified = ~dev["label_unverified"].to_numpy()
    prices = dev["price"].to_numpy()[is_verified]
    hosts = dev["host_id"].to_numpy()[is_verified]
    verified = {kind: values[is_verified] for kind, values in predictions.items()}
    hits = {
        kind: is_within_tolerance(prices, values) for kind, values in verified.items()
    }
    fold_of_row = np.empty(len(dev), dtype=int)
    for fold, (_, test_rows) in enumerate(make_host_folds(dev, N_OUTER_FOLDS)):
        fold_of_row[test_rows] = fold

    scores = pd.DataFrame(
        {kind: score_predictions(prices, values) for kind, values in verified.items()}
    ).T
    fold_shares = pd.DataFrame(hits).groupby(fold_of_row[is_verified]).mean() * 100
    scores["fold_sd"] = fold_shares.std()
    gaps = {
        kind: bootstrap_hit_gap(hits[kind], hits[BASELINE_KIND], hosts) for kind in hits
    }
    scores[["gap", "gap_low", "gap_high"]] = pd.DataFrame(gaps).T.to_numpy()
    scores["predict_ms"] = pd.Series(predict_ms)
    scores = scores.sort_values(["within_20_pct", "mdape_pct"], ascending=[False, True])

    eligible = [kind for kind in scores.index if get_kind(kind).can_win]
    leader = eligible[0]
    tied = [
        kind
        for kind in eligible
        if kind == leader or bootstrap_hit_gap(hits[leader], hits[kind], hosts)[1] <= 0
    ]
    pick = scores.loc[tied].sort_values(["mdape_pct", "predict_ms"]).index[0]
    scores["status"] = "beaten"
    scores.loc[tied, "status"] = "tied"
    scores.loc[[k for k in scores.index if k not in eligible], "status"] = "benchmark"
    if scores.loc[pick, "gap_low"] > 0:
        scores.loc[pick, "status"] = "winner"
    return scores


def build_supporting_tables(
    dev: pd.DataFrame, predictions: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Return the per-segment MAE, Unverified Label and Reference Stay tables, by title."""
    is_verified = ~dev["label_unverified"]
    is_near = is_verified & is_near_reference_stay(dev)
    is_weekend = dev["is_weekend_checkin"].astype(bool)
    segments = {
        "near": is_near,
        "weekday": is_near & ~is_weekend,
        "weekend": is_near & is_weekend,
    }
    mae, unverified, reference = {}, {}, {}
    for kind, frame in predictions.items():
        errors = (frame["prediction"] - dev["price"]).abs()[is_verified]
        mae[kind] = pd.concat(
            [
                errors.groupby(dev["room_type"]).mean(),
                errors.groupby(assign_price_band(dev["price"]), observed=False).mean(),
            ]
        )
        unverified[kind] = score_predictions(
            dev["price"][~is_verified], frame["prediction"][~is_verified]
        )
        is_hit = is_within_tolerance(dev["price"], frame["prediction"])
        premium = frame["weekend_rate"] / frame["weekday_rate"] - 1
        reference[kind] = {
            **{
                f"within_20_pct, {name}": 100 * is_hit[mask].mean()
                for name, mask in segments.items()
            },
            "median weekend premium %": 100 * premium.median(),
            "weekend below weekday %": 100 * (premium < 0).mean(),
        }
    counts = ", ".join(f"{name} {mask.sum():,}" for name, mask in segments.items())
    return {
        "MAE in £ by room type and price band": pd.DataFrame(mae).T,
        f"Unverified Labels ({(~is_verified).sum()} rows, not in the headline)": (
            pd.DataFrame(unverified).T
        ),
        f"Reference Stay check (2 nights, 7–21 days ahead; rows: {counts})": (
            pd.DataFrame(reference).T
        ),
    }


def render_report(
    scores: pd.DataFrame,
    supporting: dict[str, pd.DataFrame],
    n_rows: int,
    card: dict[str, Any] | None = None,
) -> str:
    """Return the comparison as Markdown, starting with every model's scores.

    The trained winner's holdout score is added when its ``card`` is given.
    """
    main = pd.DataFrame(
        {
            "Within ±20%": [
                f"{row.within_20_pct:.1f}% (fold sd {row.fold_sd:.1f})"
                for row in scores.itertuples()
            ],
            "MdAPE": scores["mdape_pct"].map("{:.1f}%".format).to_numpy(),
            "MAE": scores["mae_gbp"].map("£{:.1f}".format).to_numpy(),
            "Median error*": scores["median_error_gbp"]
            .map("£{:.1f}".format)
            .to_numpy(),
            "Gap to segment median, points (95% interval)": [
                f"{row.gap:+.1f} ({row.gap_low:+.1f} to {row.gap_high:+.1f})"
                for row in scores.itertuples()
            ],
            "Predict, ms per listing": scores["predict_ms"]
            .map("{:.3f}".format)
            .to_numpy(),
            "Status": scores["status"].to_numpy(),
        },
        index=scores.index,
    )
    winners = scores.index[scores["status"] == "winner"]
    tied = scores.index[scores["status"] == "tied"]
    if len(winners) == 0:
        verdict = "**No winner:** no eligible model clearly beats the segment median."
    elif len(tied):
        verdict = (
            f"**Winner: {winners[0]}**, on a tie-break (lower MdAPE, then speed) "
            f"against {', '.join(tied)}."
        )
    else:
        verdict = f"**Winner: {winners[0]}**, clearly ahead of every other model."
    sections = [
        "# Model comparison results",
        f"Out-of-fold scores on {n_rows:,} verified dev listings. The holdout plays no part in this comparison.",
        to_markdown(main),
        "*Added after the results were known, to describe the typical error in pounds "
        "next to the average one. It played no part in choosing the winner.",
        verdict,
    ]
    if card:
        holdout = card["holdout"]
        sections += [
            f"## Holdout: {card['model_version']}",
            f"The saved model, trained on dev with the {len(card['form_amenities'])} "
            f"Form Amenities and scored once on {holdout['verified_rows']:,} verified "
            f"listings from unseen hosts: **{holdout['within_20_pct']:.1f}% within ±20%**, "
            f"MdAPE {holdout['mdape_pct']:.1f}%, MAE £{holdout['mae_gbp']:.1f}, "
            f"median error £{holdout['median_error_gbp']:.1f}.",
        ]
    for title, frame in supporting.items():
        rounded = frame.loc[scores.index].map("{:.1f}".format)
        sections += [f"## {title}", to_markdown(rounded)]
    return "\n\n".join(sections) + "\n"


def to_markdown(frame: pd.DataFrame) -> str:
    """Return ``frame`` as a Markdown table, with its index as the first column."""
    rows = [["Model", *frame.columns], ["---"] * (len(frame.columns) + 1)]
    rows += [[kind, *values] for kind, values in zip(frame.index, frame.to_numpy())]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def main() -> None:
    """Print every model's scores and write the report."""
    table = pd.read_parquet(MODEL_TABLE_PATH)
    predictions, units = load_units(table)
    dev, _ = split_holdout(table)
    scores = rank_models(
        dev,
        {kind: frame["prediction"].to_numpy() for kind, frame in predictions.items()},
        {
            kind: float(np.mean([unit["predict_ms_per_listing"] for unit in records]))
            for kind, records in units.items()
        },
    )
    n_rows = int((~dev["label_unverified"]).sum())
    cards = sorted(MODELS_DIR.glob(f"*/{CARD_FILE}"))
    card = json.loads(cards[0].read_text()) if cards else None
    report = render_report(
        scores, build_supporting_tables(dev, predictions), n_rows, card
    )
    REPORT_PATH.write_text(report)
    print(report)


if __name__ == "__main__":
    main()
