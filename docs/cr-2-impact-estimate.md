# Change Request CR-2: Impact Estimate

| Field | Value |
|---|---|
| **Change request ID** | CR-2 (PRD Section 4.2, Milestone M2.4) |
| **Date issued by client** | 21 Dec 2026 |
| **Date impact estimate written** | **28 Dec 2026** |
| **Author** | FleetSense Team |
| **Target release** | `v2.0.0` (submission window opens `2 Jan 2027`; deadline `7 Jan 2027, 11:59 pm IST`) |
| **Status** | Impact estimate complete — ready for implementation |

> **Change requested by client (verbatim, PRD Section 4.2):**
> *"Operations plans in four-hour shifts, not hours. Add shift-level forecasts with a prediction interval, and show how often the interval contained the actual value."*

---

## 1. Summary

FleetSense currently forecasts hourly demand (`trips`) for **265 taxi zones** and rolls those forecasts up to **11 courier districts** (client requirement FR-2.08). CR-2 extends both views into **six 4-hour operational shifts per day** (`S1`–`S6`, **42 shifts** over the 7-day horizon), adds a **nominal 80% prediction interval** `[interval_lower, interval_upper]` clipped to `>= 0`, and reports **empirical coverage (PICP)** — the share of actual shift totals contained inside the interval — overall, by `zone_tier`, by `shift_id`, and by `district_id`.

This change **does not require retraining the hourly base models from scratch** for v2.0.0: it aggregates the existing out-of-sample hourly predictions stored in `data/models/fold_predictions.parquet` (`fold_1`–`fold_4`) and calibrates shift-level prediction intervals directly from **past-fold shift residuals** (strictly `<=` fold origin, zero leakage).

---

## 2. What Changes

| Component / File | Change Required |
|---|---|
| **New: `src/fleetsense/shifts.py`** | Define the 6 shift blocks (`S1: 00:00–03:59`, `S2: 04:00–07:59`, `S3: 08:00–11:59`, `S4: 12:00–15:59`, `S5: 16:00–19:59`, `S6: 20:00–23:59`); aggregate hourly actuals, predictions, and `seasonal_naive_168h` baseline to `(zone_id, service_date, shift_id)` and `(district_id, service_date, shift_id)`; fit **split-conformal / empirical residual quantiles** (`p10`, `p90`) strictly on prior-fold shift residuals grouped by `(zone_tier, shift_id)` (and `(district_id, shift_id)` for district totals); compute **empirical coverage (PICP)**, mean interval width, and pinball loss (`0.10`, `0.90`). |
| **Evaluation & MLflow (`src/fleetsense/evaluate.py`, MLflow)** | Add a CR-2 shift-forecast & interval-coverage section to `reports/evaluation.md`; write `reports/tables/shift_forecast_folds.csv` and `reports/tables/shift_interval_coverage.csv` (overall, by `zone_tier`, by `shift_id`, by `district_id`); log `shift_mae`, `shift_sn_mae`, `interval_level = 0.80`, `shift_picp_coverage`, `shift_mean_width`, `pinball_p10`, `pinball_p90`, and CSV artefacts in MLflow. |
| **Serving & API (`src/fleetsense/serving.py`, `src/fleetsense/api.py`)** | Pre-aggregate and cache 42 four-hour shift blocks per zone and per district alongside the hourly cache (preserving `< 300 ms` p95 latency, NFR-05). Add `shifts[]` (`service_date`, `shift_id`, `shift_label`, `shift_start`, `shift_end`, `predicted_trips`, `baseline_trips`, `interval_lower`, `interval_upper`, `interval_level`) and `prediction_interval` metadata (`level`, `calibration_method`, `backtest_empirical_coverage`) to `/forecasts/{zone_id}` and `/forecasts/districts/{district_id}`, plus dedicated `GET /forecasts/{zone_id}/shifts` and `GET /forecasts/districts/{district_id}/shifts` endpoints. |
| **Tests (`tests/test_shifts.py`, `tests/test_api.py`)** | Unit tests for shift assignment (`0..23` → `S1..S6`), exact 4-hour sum conservation, leak-free residual calibration (future fold residuals excluded), coverage math (`lower <= actual <= upper`), non-negative clipping (`0 <= lower <= upper`), district shift rollup reconciliation, and API endpoint schema/validation tests. |
| **Makefile (`Makefile`)** | Add a `shifts` target (`uv run python -m fleetsense.shifts`). |
| **Docs & deliverables** | Add `docs/decisions/0004-prediction-interval-calibration.md` (recording nominal `80%` level and conformal grouping vs. naive hourly quantile summing), include shift coverage in the model card (FR-2.07), and record CR-2 outcome in `docs/release-notes.md` (D-2.7). |
| **Unchanged** | Raw TLC ingestion (`pipeline.py`), pre-feature validation (`validation.py`), DuckDB warehouse schema (`sql/`), feature table (`features.py`), and hourly model training (`train.py`) do **not** change. |

---

## 3. Effort Estimate

Total estimated effort: **13–16 person-hours (~2 working days)** for 1–2 team members, leaving comfortable buffer before the submission window opens (`2 Jan 2027`) and final deadline (`7 Jan 2027`).

| Workstream | Tasks | Est. Effort | Owner |
|---|---|---:|---|
| **Shift aggregation & calibration module** | Build `src/fleetsense/shifts.py` (zone + district shift rollups, fold-safe conformal quantiles, coverage/width/pinball metrics, CSV outputs) | `4–5 h` | ML Engineer |
| **MLflow logging & evaluation report** | Log CR-2 metrics/artefacts, add CR-2 coverage tables to `reports/evaluation.md` and ADR `0004` | `2 h` | ML Engineer / Analyst |
| **FastAPI serving & cache updates** | Add shift payloads to existing endpoints, add `/shifts` endpoints, verify OpenAPI docs & `< 300 ms` p95 latency | `3–4 h` | Platform Engineer |
| **Automated tests & CI** | Write `tests/test_shifts.py`, extend `tests/test_api.py`, run `ruff`, `pytest`, and PR CI check | `2–3 h` | ML / Platform Engineer |
| **Dashboard / docs / release notes** | Surface shift intervals (if dashboard view updated), update model card & D-2.7 release notes with actual coverage outcome | `2 h` | Analyst |
| **Total** | | **`13–16 h` (~2 days)** | |

---

## 4. Risk Register and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| **Interval miscalibration on holiday shocks** (`fold_1` Labor Day, `fold_4` post-Thanksgiving show larger errors than regular weeks) | High | Medium | Report empirical coverage **per fold** and explicitly flag holiday-week under-coverage in the evaluation report and model card instead of reporting only an average. |
| **Naive sum of hourly quantiles yields wrong coverage** | Medium | High | Do **not** sum hourly `[p10, p90]` bounds (ignores cross-hour error correlation). Calibrate residuals directly at the **4-hour shift total** level (`y_shift - y_hat_shift`). |
| **Leakage in interval calibration** | Low | High | Compute residual quantiles strictly from **earlier folds** (e.g., evaluate Fold 4 using Fold 1–3 shift residuals; calibrate final serving intervals using Fold 1–4 out-of-sample shift residuals). Add a unit test asserting future folds are excluded. |
| **District-level bias widens or shifts intervals** (`lgbm_l1` has `-81.43` hourly bias when summed to districts) | High | Medium | Calibrate **asymmetric** quantiles (`q10`, `q90`) rather than symmetric `±|r|`, so intervals naturally center around actual residual bias; also note `statsmodels_stl_arima` / `lgbm_poisson` as `v2.1` district candidates. |
| **Small sample size for sparse calibration groups** | Medium | Low | Fall back to tier-level or global shift residuals if any `(zone_tier, shift_id)` or `(district_id, shift_id)` bucket has fewer than `30` residual observations. |
| **Partial-shift edge case (`horizon_hours` not divisible by 4)** | Low | Low | Include only complete 4-hour blocks on `/forecasts/{zone_id}` (or accept `horizon_shifts: 1..42` on `/shifts`) and document the behavior clearly in OpenAPI. |
| **DST transition alters `S1` (`00:00–03:59`)** (`2025-03-09` has 3 real hours; `2025-11-02` has 5 real hours) | Medium | Low | Document DST shift anomalies alongside ADR `0002` and flag `is_dst_*` dates when interpreting `S1` errors. |
| **API latency / payload growth (NFR-05 `< 300 ms` p95)** | Low | Medium | Precompute shift aggregates inside the startup cache (`42` shifts vs `168` hours adds minimal memory) and re-run the p95 latency benchmark on both zone and district endpoints. |

---

## 5. Schedule / Re-Plan

| Date | Deliverable |
|---|---|
| **28 Dec 2026** | CR-2 impact estimate committed *(this document)* |
| **29 Dec 2026** | Implement `src/fleetsense/shifts.py`, ADR `0004`, and `tests/test_shifts.py`; generate coverage CSVs & MLflow metrics |
| **30 Dec 2026** | Extend `serving.py`, `api.py`, and `tests/test_api.py`; verify p95 `< 300 ms` across zone + district shift endpoints |
| **31 Dec 2026** | Update `reports/evaluation.md`, model card (FR-2.07), and `docs/release-notes.md` (D-2.7) with actual CR-2 outcome |
| **2 Jan 2027** | Open release review / submission window on LogicVeda (target `v2.0.0` before `7 Jan 2027, 11:59 pm IST`) |

---

## 6. Acceptance Criteria & Outcome Tracking

- **AC-2.4**: Shift-level forecasts (`S1`–`S6`, 42 shifts) with nominal 80% prediction intervals served by the API for both taxi zones and courier districts; empirical interval coverage (how often `[lower, upper]` contained the actual shift demand) reported overall and by segment.
- **Outcome (D-2.7):** Implemented on **28 Dec 2026** in `src/fleetsense/shifts.py`, `src/fleetsense/serving.py`, `src/fleetsense/api.py`, and `docs/decisions/0004-prediction-interval-calibration.md` (MLflow run ID `efa82927c73f461cb623196911ddfe60`). Across `33,390` out-of-sample zone-shifts (`fold_2`–`fold_4`, calibrated strictly from prior folds), achieved **`76.44%`** empirical coverage (nominal `80.0%`, mean width `44.79`, shift MAE `16.98` vs SN `21.64`, `+21.55%` skill); across `1,386` district-shifts, achieved **`61.47%`** coverage (shift MAE `349.16` vs SN `427.01`, `+18.23%` skill). Under-coverage on `high` (`62.89%`), `medium` (`63.78%`), and district totals is driven by cross-week residual shift and small prior-fold district sample size (`1–3` weeks) — logged honestly for a `v2.1` scaled-residual calibration upgrade.
