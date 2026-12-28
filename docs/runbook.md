# FleetSense Phase 2 — Runbook (`v2.0.0`, D-2.8)

## 1. Rebuild everything from raw data (clean machine)

```bash
uv sync --locked
uv run python -m fleetsense.features --start 2025-01 --count 12   # validates + quarantines + builds feature table
uv run python -m fleetsense.baseline                               # seasonal-naive baseline -> MLflow + CSVs
uv run python -m fleetsense.train                                  # LightGBM (L1/Poisson) + statsmodels -> MLflow
uv run python -m fleetsense.districts                              # 265->11 district tables + rolled-up eval
uv run python -m fleetsense.shifts                                 # CR-2 4h shifts + intervals -> MLflow + JSON
uv run python -m fleetsense.evaluate                               # segmented evaluation report + losing list
uv run python -m fleetsense.serving                                # compact 3.3 MB serving cache for API
```

Or with GNU `make`:

```bash
make setup && make phase2
```

Raw TLC Parquet files are downloaded to `data/raw/` (git-ignored) and skipped if already present. Model binaries, predictions, and serving caches live under `data/models/` and `data/serving/` (also git-ignored).

To also rebuild the Phase 1 warehouse tables and dashboard export:

```bash
make all && make export
```

## 2. Add a new month of TLC data

```bash
uv run python -m fleetsense.pipeline --month 2026-01
uv run python -m fleetsense.models
uv run python -m fleetsense.export
uv run python -m fleetsense.features --start 2025-02 --count 12   # sliding 12-month window
```

Reloading an existing month replaces its rows idempotently (no duplicates in `trips_clean` or `trips_quarantine`). After updating `data/serving/`, re-package and publish a new GitHub Release serving tarball, update `SERVING_BUNDLE_URL` in Render, and trigger a manual redeploy (see Section 5).

## 3. Verify a run

- **Pre-feature validation gate (`validation_run_log` in DuckDB):**
  ```sql
  SELECT run_at, step, source_month, rows_in, rows_out, rows_quarantined, quarantine_rate, status
  FROM validation_run_log
  ORDER BY run_at DESC
  LIMIT 10;
  ```
  `rows_in` must equal `rows_out + rows_quarantined`, and `status` must be `'PASSED'`.
- **Phase 1 ingestion reconciliation (`run_log` in DuckDB):**
  ```sql
  SELECT source_month, rows_in, rows_loaded, rows_quarantined
  FROM run_log
  ORDER BY source_month;
  ```
- **MLflow experiment tracking:**
  ```bash
  uv run mlflow ui --host 127.0.0.1 --port 5000
  ```
  Confirm `fleetsense-phase2` contains `seasonal_naive_168h`, `lgbm_poisson`, `lgbm_l1` (`cf4273279cd14b5090ad681e7ca55516`), `statsmodels_stl_arima`, and `lgbm_l1_cr2_shifts` (`efa82927c73f461cb623196911ddfe60`).
- **Live Prediction API:**
  - `GET https://fleetsense-api-d2pu.onrender.com/health` → `{"status":"ok","model_loaded":true,...}`
  - `GET https://fleetsense-api-d2pu.onrender.com/version` → `model_version: "v2.0.0"`, `shifts_enabled: true`
  - `GET https://fleetsense-api-d2pu.onrender.com/docs` → Swagger UI

## 4. Roll back a release

1. Check out the previous release tag (or revert the offending PR commit on `main` via PR):
   ```bash
   git checkout v1.0.0          # local rollback inspection
   # OR on a rollback branch targeting main:
   git revert <bad-commit-sha>
   ```
2. On Render, open `fleetsense-api-d2pu` → **Events** → click **Rollback** on the previous green deploy (or point `SERVING_BUNDLE_URL` back to the prior `*-serving` GitHub Release tarball and redeploy).
3. Rebuild DuckDB locally if needed with Section 1 commands.
4. Only delete a mistakenly published tag with `git push origin :refs/tags/<tag>` after mentor confirmation.

## 5. Package and redeploy the API serving bundle on Render

```powershell
tar -czf data/fleetsense-serving-v2.0.0.tar.gz `
  data/models/lgbm_l1_fold_4.txt `
  data/serving/metadata.json `
  data/serving/recent_history.parquet `
  data/serving/shift_intervals.json
```

Upload the tarball to a GitHub Release (e.g., `v2.0.0-serving`), set `SERVING_BUNDLE_URL` in Render to the direct release download URL, and click **Manual Deploy**.

## 6. Troubleshooting

- **API returns `503 Model bundle unavailable`:** Verify `SERVING_BUNDLE_URL` points to a **Published** (not Draft) GitHub Release in a public repo, and check Render startup logs for `curl`/`tar` errors.
- **Linux `FileNotFoundError` for model path:** Confirm `data/serving/metadata.json` stores `"model_path": "data/models/lgbm_l1_fold_4.txt"` with forward slashes (fixed in `src/fleetsense/serving.py`).
- **Render free-tier slow first request:** Free instances sleep after inactivity; send one warm-up call to `/health` before timing or demoing.
- **Validation halts with `DataQualityError`:** Inspect the latest `'FAILED'` row in `validation_run_log` and `SELECT reason, count(*) FROM trips_quarantine GROUP BY 1;`.
- **Download times out:** Re-run the command; completed files in `data/raw/` are skipped automatically.
- **Schema error after a TLC format change:** Inspect `RAW_TRIPS_SCHEMA` in `src/fleetsense/validation.py` and `REQUIRED` in `src/fleetsense/pipeline.py`.
