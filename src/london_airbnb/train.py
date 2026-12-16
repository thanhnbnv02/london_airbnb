"""Train the winning kind on dev, score the holdout once and save the model (D26).

Run ``python -m london_airbnb.train <kind>`` (``make train``). It writes
``models/<kind>/model.joblib`` and ``card.json``.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import optuna
import pandas as pd

from london_airbnb.evaluate import score_predictions
from london_airbnb.form import FORM_AMENITIES, apply_form
from london_airbnb.kinds import KINDS, get_kind
from london_airbnb.kinds.base import CARD_FILE, MODELS_DIR, hash_model
from london_airbnb.pipeline import MODEL_TABLE_PATH, hash_table
from london_airbnb.splits import N_OUTER_FOLDS, split_holdout
from london_airbnb.tune import (
    N_TRIALS,
    TUNING_DIR,
    search_params,
)


def train(
    table: pd.DataFrame,
    kind: str,
    *,
    form: dict[str, list[str]] = FORM_AMENITIES,
    n_trials: int = N_TRIALS,
    models_dir: Path = MODELS_DIR,
    tuning_dir: Path = TUNING_DIR,
) -> dict[str, Any]:
    """Tune and fit ``kind`` on dev, save it, score the holdout and return its card.

    The holdout may be scored only once, for any kind, so this refuses to run
    when a card already exists in ``models_dir``.
    """
    existing = sorted(models_dir.glob(f"*/{CARD_FILE}"))
    if existing:
        raise ValueError(f"the holdout was already scored, see {existing[0]}")

    dev, holdout = split_holdout(apply_form(table, form))
    model_class = get_kind(kind)
    params, dev_error = search_params(
        model_class,
        dev,
        n_folds=N_OUTER_FOLDS,
        n_trials=n_trials,
        study_path=tuning_dir / kind / "final.db",
        table_hash=hash_table(dev),
    )
    model = model_class(params).fit(dev)
    model_dir = models_dir / kind
    model.save(model_dir)

    is_verified = ~holdout["label_unverified"]
    predictions = pd.Series(model.predict(holdout), index=holdout.index)
    card = {
        "kind": kind,
        "model_version": hash_model(kind, model_dir),
        "table_hash": hash_table(table),
        "trained_on": {"split": "dev", "rows": len(dev)},
        "params": params,
        "dev_cv_log_mae": dev_error,
        "holdout": {
            "verified_rows": int(is_verified.sum()),
            **score_predictions(
                holdout["price"][is_verified], predictions[is_verified]
            ),
        },
        "holdout_unverified": {
            "rows": int((~is_verified).sum()),
            **score_predictions(
                holdout["price"][~is_verified], predictions[~is_verified]
            ),
        },
        "form_amenities": form,
    }
    (model_dir / CARD_FILE).write_text(json.dumps(card, indent=2) + "\n")
    return card


def main() -> None:
    """Train, score and save one kind with the reviewed Form Amenities."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "kind", choices=[kind for kind in KINDS if get_kind(kind).can_win]
    )
    kind = parser.parse_args().kind
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    card = train(pd.read_parquet(MODEL_TABLE_PATH), kind)
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
