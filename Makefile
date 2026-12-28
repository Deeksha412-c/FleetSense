.DEFAULT_GOAL := help
.PHONY: help setup lint test run models export eda all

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

export:  ## Export dashboard aggregates
	uv run python -m fleetsense.export

eda:  ## Build exploratory charts and tables
	uv run python -m fleetsense.eda

all: run models  ## Rebuild the warehouse from raw data