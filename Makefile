.PHONY: test format model-table

test:
	uv run pytest -q

format:
	uv run black src tests
	uv run isort src tests

# Build data/processed/listings_model.parquet from data/raw/listings.csv.gz.
model-table:
	uv run london-airbnb
