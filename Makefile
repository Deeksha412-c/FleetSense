.DEFAULT_GOAL := help
.PHONY: help setup lint test run models validate features baseline train districts shifts evaluate serve-prep serve export eda all phase2

help:  ## Show this list of commands
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

setup:  ## Install dependencies from the lock file
	uv sync --locked

lint:  ## Run ruff
	uv run ruff check .

test:  ## Run pytest
	uv run pytest -q

run:  ## Download, validate and load 12 months of trips
	uv run python -m fleetsense.pipeline --start 2025-01 --count 12

models:  ## Build the warehouse tables
	uv run python -m fleetsense.models

validate:  ## Run pre-feature data-quality checks, quarantine bad rows, and log counts
	uv run python -m fleetsense.validation --start 2025-01 --count 12

features:  ## Validate raw Parquet and build the zone-hour feature table via DuckDB
	uv run python -m fleetsense.features --start 2025-01 --count 12

baseline:  ## Score seasonal-naive baseline across rolling-origin folds and log to MLflow
	uv run python -m fleetsense.baseline

train:  ## Train LightGBM and statsmodels models, compare vs seasonal-naive, log to MLflow
	uv run python -m fleetsense.train

districts:  ## Materialize courier district tables and rolled-up forecast evaluation
	uv run python -m fleetsense.districts

shifts:  ## Evaluate CR-2 4-hour shift forecasts, conformal intervals, and coverage
	uv run python -m fleetsense.shifts

evaluate:  ## Generate segmented evaluation report with losing segments named
	uv run python -m fleetsense.evaluate

serve-prep:  ## Build compact history cache and metadata for FastAPI serving
	uv run python -m fleetsense.serving

serve:  ## Start the FastAPI prediction API locally (zone + district views)
	uv run uvicorn fleetsense.api:app --host 127.0.0.1 --port 8000

export:  ## Export dashboard aggregates
	uv run python -m fleetsense.export

eda:  ## Build exploratory charts and tables
	uv run python -m fleetsense.eda

all: run models  ## Rebuild the warehouse from raw data

phase2: validate features baseline train districts shifts evaluate serve-prep  ## Rebuild full Phase 2 forecasting pipeline and serving cache