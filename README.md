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



\# Data-quality report (D-1.4)



\*\*Scope:\*\* NYC TLC yellow-taxi trips, 2025-01 to 2025-12.



\## Result

Rows in 48,722,602 = loaded 45,327,684 + quarantined 3,394,918 (7.0%).

Reconciled per month in `run\_log` (all 12 months `ok = true`).



\## Checks run (all in `pipeline.py`)

| Check | Reason code |

|---|---|

| Schema: required columns present | pandera, fails the run |

| Pickup or drop-off missing | NULL\_TIMESTAMP |

| Drop-off not after pickup | DROPOFF\_NOT\_AFTER\_PICKUP |

| Pickup outside the file's month | PICKUP\_OUTSIDE\_MONTH |

| Negative fare | NEGATIVE\_FARE |

| Negative distance | NEGATIVE\_DISTANCE |

| Zone ID missing or not in the lookup | UNKNOWN\_ZONE |



\## Quarantined records by reason

<paste the table from quarantine\_reasons.csv>



\## Quarantine rate by month

Ranges from 2.5% (December) to 10.9% (November). <one sentence on why, after you look at the reasons by month>



\## Anomalies kept in the warehouse

<paste counts from anomalies\_in\_clean\_data.csv>. See `docs/decisions/0001-anomalies.md`.



\## Limitations

Validation rules are logical, not statistical, so unusual but valid trips remain.

