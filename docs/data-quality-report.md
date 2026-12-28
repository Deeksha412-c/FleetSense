# Data-Quality Report (D-2.4)

**Scope:** NYC TLC Yellow Taxi Trip Records, `2025-01` through `2025-12` (`12` monthly Parquet files) + `taxi_zone_lookup.csv` (`265` zones).
**Enforcement:** Pre-feature validation gate in [validation.py](../src/fleetsense/validation.py) (`validation_run_log` and `trips_quarantine` in DuckDB).

## Summary & reconciliation

| Metric | Count | Share of rows in |
|---|---:|---:|
| **Rows in** | `48,722,602` | `100.00%` |
| **Valid rows passed to features (`rows_out`)** | `45,327,684` | `93.03%` |
| **Quarantined rows (`trips_quarantine`)** | `3,394,918` | `6.97%` |
| **Reconciliation (`rows_in == rows_out + rows_quarantined`)** | **Exact match** | Status: **`PASSED`** |

`validation_run_log` entry recorded `2026-12-28`: `step='validate_before_features'`, `source_month='2025-01..2025-12'`, `quarantine_rate=0.0697` (threshold: `<= 0.25`), `status='PASSED'`.

## Checks run (hard stop before features)

1. **Raw schema check (`RAW_TRIPS_SCHEMA`, Pandera):** Verifies all 12 required TLC columns exist (with `nullable=True` so null values are quarantined row-by-row rather than dropped).
2. **Row-level quarantine checks (DuckDB):** Every failing row is written idempotently per `source_month` into `trips_quarantine` with a `reason` column — never dropped silently:
   - `NULL_TIMESTAMP`: `pickup_at IS NULL OR dropoff_at IS NULL`
   - `DROPOFF_NOT_AFTER_PICKUP`: `dropoff_at <= pickup_at`
   - `PICKUP_OUTSIDE_MONTH`: pickup month does not match the source Parquet file's `YYYY-MM`
   - `NEGATIVE_FARE`: `fare_amount < 0`
   - `NEGATIVE_DISTANCE`: `trip_distance < 0`
   - `UNKNOWN_ZONE`: `pu_zone_id` or `do_zone_id` missing or not in `taxi_zone_lookup.csv`
3. **Hard-stop gates (`DataQualityError`):** Halts pipeline before features run if input has `0` rows, `rows_out == 0`, reconciliation fails, or `quarantine_rate > max_quarantine_rate` (`0.25`). Always logs `'FAILED'` to `validation_run_log` first.
4. **Clean-row Pandera verification (`build_clean_trips_schema`):** Re-validates a sample of surviving rows (`nullable=False` timestamps, `dropoff_at > pickup_at`, `fare_amount >= 0`, `trip_distance >= 0`, valid zone IDs).

## Quarantined records by reason

Source: [validation_quarantine_summary.csv](../reports/tables/validation_quarantine_summary.csv)

| Reason code | Quarantined rows | % of rows in |
|---|---:|---:|
| `NEGATIVE_FARE` | `2,848,400` | `5.8462%` |
| `DROPOFF_NOT_AFTER_PICKUP` | `546,304` | `1.1213%` |
| `PICKUP_OUTSIDE_MONTH` | `214` | `0.0004%` |
| `NULL_TIMESTAMP` | `0` | `0.0000%` |
| `NEGATIVE_DISTANCE` | `0` | `0.0000%` |
| `UNKNOWN_ZONE` | `0` | `0.0000%` |
| **Total** | **`3,394,918`** | **`6.9679%`** |

## Special data characteristics preserved & documented

- **Zero-demand zone-hours:** `hourly_demand` omits zero-trip zone-hours; the feature spine explicitly fills `921,394` missing cells (`39.7%` of `265 × 8,760`) with `0`.
- **Zero-trip & non-geographic zones:** `103`, `104`, `110` have `0` trips across 2025; `264` (`Unknown`) and `265` (`Outside of NYC`) are kept for reconciliation and flagged in API `warnings[]`.
- **DST wall-clock timestamps:** `2025-03-09 02:00` does not exist; `2025-11-02 01:00` combines two wall-clock hours (`is_dst_spring_forward`, `is_dst_fall_back` flags added).
- **Phase 1 anomalies decision:** See [decisions/0001-anomalies.md](decisions/0001-anomalies.md).

## Limitations

Validation rules are logical (impossible records), not statistical outlier filters, so unusually long, zero-distance, or very high-fare valid trips remain in the warehouse and feature table.
