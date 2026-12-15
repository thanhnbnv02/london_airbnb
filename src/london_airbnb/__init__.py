import logging
from pathlib import Path

from london_airbnb.pipeline import build_model_table

RAW_LISTINGS_PATH = Path("data/raw/listings.csv.gz")
PROCESSED_DIR = Path("data/processed")


def main() -> None:
    """Build the modelling table from the raw listings."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    build_model_table(RAW_LISTINGS_PATH, PROCESSED_DIR)
