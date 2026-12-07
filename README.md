\# FleetSense: Phase 1 (Data Foundation and Operations Analytics)



Demand analytics for MetroCab (a fictional NYC taxi operator), built on the public NYC TLC

yellow-taxi trip records. Release \*\*v1.0.0\*\*, LogicVeda Data Science \& Analytics internship.



\*\*Deployed dashboard:\*\* <Streamlit URL>

\*\*Findings report:\*\* `reports/findings.pdf`  |  \*\*Docs:\*\* `docs/`



\## What it does

1\. Downloads 12 months (2025-01 to 2025-12) of yellow-taxi trips and the zone lookup.

2\. Validates every row. Failing rows go to `trips\_quarantine` with a reason code and are never silently dropped.

3\. Loads clean trips into DuckDB and builds the warehouse: `dim\_zones`, `dim\_calendar`, `fact\_trips`, `hourly\_demand`.

4\. Serves a Streamlit operations dashboard, including CR-1 (revenue with and without tolls and surcharges, per zone).



\## Quick start

Requires Python 3.11+ and \[uv](https://docs.astral.sh/uv/).



```bash

cp .env.example .env     # optional, defaults work

make setup               # install from the lock file

make all                 # download, validate, load, build models (one command)

make test                # unit tests

make export              # write the dashboard's aggregate Parquet files

uv run streamlit run dashboard/app.py

```



Without make (e.g. Windows PowerShell): `uv sync`, then

`uv run python -m fleetsense.pipeline --start 2025-01 --count 12` and `uv run python -m fleetsense.models`.



\*\*Add a new month:\*\* `uv run python -m fleetsense.pipeline --month 2026-01` (re-running a month never duplicates rows).



\## Results (12 months)

\- Rows in: 48,722,602; loaded: 45,327,684; quarantined: 3,394,918 (reconciled per month in `run\_log`).

\- Load + validate time: 16 s (requirement: under 15 minutes). Downloads are excluded.



\## Project layout

```

src/fleetsense/   download, pipeline (validate + load), models, export, eda

sql/              warehouse models and metric definitions (numbered, run in order)

dashboard/        Streamlit app and exported aggregate data

tests/            pytest unit tests (run in CI)

docs/             metrics, decision log, data-quality report, runbook, release notes

reports/          figures, tables, findings report

```



\## Data

Raw TLC data is downloaded by script and never committed (`data/` is git-ignored). The dashboard reads only

small aggregate exports from `dashboard/data/`. Source: NYC TLC Trip Record Data.



\## Metric definitions

See `docs/metrics.md`. Metrics are defined once, in `sql/03\_fact\_trips.sql` and `sql/04\_hourly\_demand.sql`.



\## Quality and process

CI (GitHub Actions) runs lint, tests and secret scanning on every push. Decisions are in `docs/decisions/`.

Changes go through pull requests.

