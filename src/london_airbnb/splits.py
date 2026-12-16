"""Host-grouped splits shared by every model, so no host is in both train and test.

39% of listings have a near-identical twin from the same host, so a split that
ignores hosts would score a model on listings it has effectively seen.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

HOLDOUT_SHARE = 0.2
HOLDOUT_SEED = 0
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3


def split_holdout(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(dev, holdout)``, with 20% of hosts in the holdout.

    Both get a fresh index. The split depends on the table's row order, which
    ``build_model_table`` keeps fixed.
    """
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=HOLDOUT_SHARE, random_state=HOLDOUT_SEED
    )
    dev_positions, holdout_positions = next(
        splitter.split(table, groups=table["host_id"])
    )
    return (
        table.iloc[dev_positions].reset_index(drop=True),
        table.iloc[holdout_positions].reset_index(drop=True),
    )


def make_host_folds(
    table: pd.DataFrame, n_folds: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return ``(train, test)`` row positions for each of ``n_folds`` host-grouped folds."""
    return list(GroupKFold(n_folds).split(table, groups=table["host_id"]))
