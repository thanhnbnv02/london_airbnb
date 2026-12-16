"""The model registry: every model compared in plan 02, by kind name.

Each kind is one module with a :class:`~london_airbnb.kinds.base.PriceModel`
subclass. To add one, write the module and register its class here; the
contract tests in ``tests/test_kinds.py`` then cover it.
"""

from importlib import import_module

from london_airbnb.kinds.base import PriceModel

BASELINE_KIND = "segment_median"
_KIND_CLASSES = {
    "dummy": "DummyMedian",
    BASELINE_KIND: "SegmentMedian",
    "knn": "ComparableKnn",
    "ridge": "RidgeModel",
    "random_forest": "RandomForestModel",
    "lightgbm": "LightGBMModel",
    "xgboost": "XGBoostModel",
    "catboost": "CatBoostModel",
}
KINDS = tuple(_KIND_CLASSES)


def get_kind(kind: str) -> type[PriceModel]:
    """Return the model class registered as ``kind``.

    Imported on demand: serving installs only the winner's library, so loading
    it must not import the other models' libraries.
    """
    if kind not in _KIND_CLASSES:
        raise ValueError(f"unknown kind {kind!r}, expected one of {list(KINDS)}")
    return getattr(
        import_module(f"london_airbnb.kinds.{kind}_model"), _KIND_CLASSES[kind]
    )
