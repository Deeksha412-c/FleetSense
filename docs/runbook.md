\# Runbook (D-1.8)



\## Rebuild everything from raw data

&#x20;   uv sync --locked

&#x20;   uv run python -m fleetsense.pipeline --start 2025-01 --count 12

&#x20;   uv run python -m fleetsense.models

&#x20;   uv run python -m fleetsense.export

(or `make setup \&\& make all \&\& make export`). Raw files are downloaded to `data/raw/`; a month that is

already downloaded is skipped, and reloading a month replaces its rows (no duplicates).



\## Add a new month

&#x20;   uv run python -m fleetsense.pipeline --month 2026-01

&#x20;   uv run python -m fleetsense.models

&#x20;   uv run python -m fleetsense.export

Commit the refreshed `dashboard/data/\*.parquet` and push to redeploy the dashboard.



\## Verify a run

Row counts in and out per month are in the `run\_log` table:

&#x20;   SELECT source\_month, rows\_in, rows\_loaded, rows\_quarantined FROM run\_log ORDER BY run\_at DESC;

`rows\_in` must equal `rows\_loaded + rows\_quarantined`.



\## Roll back a release

1\. `git checkout <previous-tag>` (or `git revert <bad-commit>` on main and push).

2\. Rebuild the warehouse with the rebuild commands above.

3\. Re-export, push, and the dashboard redeploys.

Delete the bad tag with `git push origin :refs/tags/<tag>` only if it was published by mistake.



\## Troubleshooting

\- Download times out: rerun the same command; finished files are skipped.

\- Schema error after a TLC format change: see the pandera check in `pipeline.py`.

