"""Nested cross-validation: tune and score one model kind on one outer fold.

Run ``python -m london_airbnb.tune <kind> <fold>`` (``make tune``). Each kind
and fold is an independent unit with its own files in
``data/processed/tuning/<kind>/``:

- ``fold<k>.db``: the Optuna study, which lets an interrupted run resume;
- ``fold<k>.parquet``: predictions for the outer test fold;
- ``fold<k>.json``: the chosen parameters. Written last, so it marks the unit as finished.
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd

from london_airbnb.evaluate import mean_absolute_log_error
from london_airbnb.kinds import KINDS, PriceModel, get_kind
from london_airbnb.modeling import set_reference_stay
from london_airbnb.pipeline import MODEL_TABLE_PATH, hash_table
from london_airbnb.splits import (
    N_INNER_FOLDS,
    N_OUTER_FOLDS,
    make_host_folds,
    split_holdout,
)

logger = logging.getLogger(__name__)

TUNING_DIR = Path("data/processed/tuning")
N_TRIALS = 100
# Random trials before the sampler starts learning and the pruner may stop a trial.
N_STARTUP_TRIALS = 10


def search_params(
    model_class: type[PriceModel],
    train: pd.DataFrame,
    *,
    n_folds: int,
    n_trials: int,
    study_path: Path,
    table_hash: str,
) -> tuple[dict[str, Any], float]:
    """Return the best hyperparameters for ``train`` and their cross-validated error.

    Minimises the mean absolute error of log(price) over host-grouped folds of
    ``train``, scored on rows whose label could be verified. The first trial is
    the kind's defaults. An existing study for the same table is resumed, and a
    study for another table is never mixed in.
    """
    folds = [
        (train.iloc[fit_rows], _keep_verified(train.iloc[validation_rows]))
        for fit_rows, validation_rows in make_host_folds(train, n_folds)
    ]

    def score_trial(trial: optuna.Trial) -> float:
        params = model_class.suggest_params(trial)
        errors, tree_counts = [], []
        for step, (fold_train, validation) in enumerate(folds):
            model = model_class(params).fit(fold_train, validation)
            errors.append(
                mean_absolute_log_error(validation["price"], model.predict(validation))
            )
            if "n_estimators" in model.params:
                tree_counts.append(model.params["n_estimators"])
            trial.report(float(np.mean(errors)), step)
            if step < len(folds) - 1 and trial.should_prune():
                raise optuna.TrialPruned()
        if tree_counts:
            params["n_estimators"] = int(np.median(tree_counts))
        trial.set_user_attr("params", params)
        return float(np.mean(errors))

    study_path.parent.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{study_path}"
    study = optuna.create_study(
        study_name=table_hash, storage=storage, load_if_exists=True
    )
    n_done = _count_finished(study)
    if not study.trials:
        tunable = model_class.suggest_params(
            optuna.trial.FixedTrial(model_class.default_params)
        )
        study.enqueue_trial(tunable)
    # Reseeding by progress stops a resumed study from repeating its first trials.
    study.sampler = optuna.samplers.TPESampler(
        seed=len(study.trials), n_startup_trials=N_STARTUP_TRIALS, multivariate=True
    )
    study.pruner = optuna.pruners.MedianPruner(
        n_startup_trials=N_STARTUP_TRIALS, n_warmup_steps=0
    )
    study.optimize(score_trial, n_trials=max(0, n_trials - n_done), gc_after_trial=True)
    return study.best_trial.user_attrs["params"], study.best_value


def run_unit(
    table: pd.DataFrame,
    kind: str,
    fold: int,
    *,
    n_trials: int = N_TRIALS,
    out_dir: Path = TUNING_DIR,
) -> None:
    """Tune ``kind`` on one outer fold's training rows and save its test-fold predictions.

    Does nothing when the same unit is already finished for this table.
    """
    table_hash = hash_table(table)
    unit_path = out_dir / kind / f"fold{fold}.json"
    if unit_path.exists():
        saved = json.loads(unit_path.read_text())
        if saved["table_hash"] == table_hash and saved["n_trials"] >= n_trials:
            logger.info("%s fold %d: already finished, skipping", kind, fold)
            return

    dev, _ = split_holdout(table)
    train_rows, test_rows = make_host_folds(dev, N_OUTER_FOLDS)[fold]
    train = dev.iloc[train_rows].reset_index(drop=True)
    test = dev.iloc[test_rows].reset_index(drop=True)
    model_class = get_kind(kind)

    started = time.perf_counter()
    params, inner_error = {}, None
    if model_class.default_params:
        params, inner_error = search_params(
            model_class,
            train,
            n_folds=N_INNER_FOLDS,
            n_trials=n_trials,
            study_path=unit_path.with_suffix(".db"),
            table_hash=table_hash,
        )
    model = model_class(params).fit(train)
    tuning_minutes = (time.perf_counter() - started) / 60

    started = time.perf_counter()
    predictions = model.predict(test)
    predict_seconds = time.perf_counter() - started

    unit_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "id": test["id"],
            "prediction": predictions,
            "weekday_rate": model.predict(set_reference_stay(test, is_weekend=False)),
            "weekend_rate": model.predict(set_reference_stay(test, is_weekend=True)),
        }
    ).to_parquet(unit_path.with_suffix(".parquet"), index=False)
    unit = {
        "kind": kind,
        "fold": fold,
        "table_hash": table_hash,
        "n_trials": n_trials,
        "params": params,
        "inner_log_mae": inner_error,
        "tuning_minutes": tuning_minutes,
        "predict_ms_per_listing": 1_000 * predict_seconds / len(test),
    }
    unit_path.write_text(json.dumps(unit, indent=2) + "\n")
    logger.info("%s fold %d: finished in %.1f min", kind, fold, tuning_minutes)


def _keep_verified(table: pd.DataFrame) -> pd.DataFrame:
    return table[~table["label_unverified"]]


def _count_finished(study: optuna.Study) -> int:
    finished = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    return sum(trial.state in finished for trial in study.trials)


def main() -> None:
    """Tune and score one kind on one outer fold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("fold", type=int, choices=range(N_OUTER_FOLDS))
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    parser.add_argument("--out-dir", type=Path, default=TUNING_DIR)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_unit(
        pd.read_parquet(MODEL_TABLE_PATH),
        args.kind,
        args.fold,
        n_trials=args.trials,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
