# Test Report (D-2.5)

**Date:** `28 Dec 2026`
**Environment:** Python `3.11.0` (`uv.lock`), `pytest 9.2.0`, `ruff 0.17.6`
**CI workflow:** [.github/workflows/ci.yml](../.github/workflows/ci.yml) (`make help`, `make setup`, `make lint`, `make test`, plus `gitleaks/gitleaks-action@v2` secret scanning) — runs on `main`, pull requests, and `v*` tags.
**Actions page:** https://github.com/Deeksha412-c/FleetSense/actions *(update with the final `v2.0.0` tag run link after tagging)*

## Summary

| Check | Command | Result |
|---|---|---|
| **Lint** | `uv run --offline --locked ruff check .` | **`All checks passed!`** (`exit 0`) |
| **Unit & API tests** | `uv run --offline --locked pytest -v` | **`40 passed, 0 failed`** (`3` upstream deprecation warnings, `44.60 s`) |
| **Secret scanning** | `gitleaks/gitleaks-action@v2` (in CI) | Passes on `main` (see GitHub Actions) |

## Test breakdown by file (`40` tests across `14` test files)

| Test file | Tests | What is covered |
|---|---:|---|
| `tests/test_pipeline.py` | `1` | Phase 1 ingestion, quarantine, and monthly idempotency |
| `tests/test_validation.py` | `4` | All 6 quarantine rules, idempotency, `validation_run_log` counts, hard-stop gates (missing column, high quarantine rate, all-invalid rows) |
| `tests/test_features_spine.py` | `2` | Zero-filled hourly spine, invalid filtering, `is_airport`, empty-path guard |
| `tests/test_features_calendar.py` | `3` | US DST date calculation, calendar/cyclical features, empty-table guard |
| `tests/test_features_holidays.py` | `3` | 11 US federal holidays (incl. Juneteenth), eve/day-after/cross-year, `lag_168h_is_holiday` |
| `tests/test_features_lags.py` | `2` | Minimal 3-hour past-only lag check, `168h`–`672h` offsets, per-zone isolation |
| `tests/test_features_rolling.py` | `2` | Exact closed-form rolling & 4w same-slot math, warm-up `NULL`s, trend ratio upper bound |
| `tests/test_features_leakage.py` | `5` | Truncation-invariance check across 168h horizon for all production functions + end-to-end Parquet/DuckDB + **3 negative controls** (`lead(1)`, `lag(167)`, rolling ending `167 PRECEDING`) |
| `tests/test_baseline.py` | `4` | Week-1 `NULL` check & 168h copy, cutoff-scoped `zone_tier`, metric math + zero `WAPE`, single MLflow run |
| `tests/test_train.py` | `3` | Fold isolation & LightGBM prediction, `STLForecast` + `ARIMA(1,0,0)` active & zero series, comparison tables |
| `tests/test_districts.py` | `4` | 265-zone → 11-district mapping integrity, exact sum conservation, unmapped-zone rejection, DuckDB materialization |
| `tests/test_shifts.py` | `4` | Shift ID mapping (`S1`–`S6`), 4-hour block completeness guard, interval/coverage/pinball math, strict prior-fold calibration non-leakage |
| `tests/test_api.py` | `2` | Dual zone + district views & reconciliation, CR-2 `/shifts` endpoints, OpenAPI schema paths, `404`/`422`/`503` handling |
| `tests/test_evaluate.py` | `1` | Segmented tables, hour-of-day check, named losing segments in `evaluation.md` |
| **Total** | **`40`** | **`14` test files — `100%` passing** |

## Upstream warnings (non-fatal)
- `StarletteDeprecationWarning`: `httpx` with `starlette.testclient` (`TestClient`).
- `Pandas4Warning`: unseen `service_zone` category in `tests/test_api.py`'s tiny 3-zone synthetic fixture (`serving.py`).
- `SADeprecationWarning`: SQLAlchemy `noload` inside MLflow's tracking store.
