# 0004: CR-2 four-hour shift prediction interval calibration

**Date:** 28 Dec 2026
**Status:** Accepted for Phase 2 (`v2.0.0`, CR-2)
**Related:** PRD Section 4.2 (`CR-2`), `AC-2.4`, `NFR-03`, `NFR-04`; `docs/cr-2-impact-estimate.md`

## Context

Operations plans couriers in **four-hour shifts** (`S1` `00:00–03:59` through `S6` `20:00–23:59`, 42 shifts over the 7-day horizon) and requires a prediction interval alongside empirical coverage (how often the interval contained the actual value).

## Decision

1. **Nominal interval level:** **80%** (`[p10, p90]`, `alpha_low = 0.10`, `alpha_high = 0.90`), clipped to `0 <= interval_lower <= interval_upper`.
2. **Aggregate first, calibrate at the shift level:** Sum the 4 hourly point forecasts into each shift total (asserting `n_hours == 4` per block), then compute **asymmetric signed empirical residual quantiles** (`q10`, `q90` of `actual_shift_trips - pred_shift_trips`).
   - Do **not** naively sum hourly `[p10, p90]` bounds (ignores positive cross-hour error correlation and miscalibrates shift widths).
   - Signed quantiles automatically recenter intervals around model bias (especially important when `lgbm_l1` predictions are summed across zones in a courier district).
3. **Hierarchical grouping with minimum sample fallback (`MIN_GROUP_SAMPLES = 30`):**
   - Zone view: `(zone_tier, shift_id)` → `zone_tier` → `shift_id` → global.
   - District view: `(district_id, shift_id)` → `district_id` → `shift_id` → global.
4. **Leak-free evaluation vs. serving calibration:**
   - Out-of-sample coverage (`reports/tables/shift_interval_coverage.csv`) evaluates `fold_2`, `fold_3`, and `fold_4` using residuals strictly from **earlier folds** (`fold_1` has no prior fold and is excluded from OOS coverage).
   - Final serving intervals (`data/serving/shift_intervals.json`) fit quantiles on all 4 completed backtest folds (`fold_1`–`fold_4`, strictly prior to `2025-12-31 23:00`).

## Limitations

- Empirical coverage varies across folds when demand shocks (such as Thanksgiving week in `fold_4`) exceed prior-fold residuals; coverage is reported per fold, per `zone_tier`, per `shift_id`, and per `district_id`.
- DST spring-forward (`2025-03-09`) and fall-back (`2025-11-02`) affect real elapsed duration inside `S1` (`00:00–03:59`).
