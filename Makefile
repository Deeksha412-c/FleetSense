.PHONY: setup lint test run

setup:
	uv sync --locked

lint:
	uv run ruff check .

test:
	uv run pytest -q

run:
	uv run python -m fleetsense.pipeline --month 2025-01