# 0002: Feature list and time-window leakage review

**Date:** 28 Dec 2026
**Status:** Accepted for Phase 2 feature pipeline (`src/fleetsense/features.py`)
**Related:** PRD `FR-2.01`, `NFR-03`, `NFR-06`, `AC-2.2`; `docs/technical-design.md` Section 3

## Context

FleetSense Phase 2 forecasts hourly pickup demand per NYC taxi zone for a **7-day (168-hour) horizon**:
given forecast origin $t_0$ (the last complete observed hour), every target hour is $t = t_0 + h$ with
$h \in \{1, 2, \dots, 168\}$.

Any historical feature reading trips after $t_0$ leaks future information. In a single global
feature table (one row per `(zone_id, pickup_hour)` used for both training and inference), a lag or
rolling window is guaranteed leak-free across all horizons $h \in \{1..168\}$ if and only if its
**latest observation timestamp is $\le t - 168\text{h}$**, because:

$$t - 168 = (t_0 + h) - 168 \le t_0 \quad \forall\, h \in \{1, \dots, 168\}$$

## Reviewed feature inventory and time windows (35 columns)

| Column | Type | Built by | Formula / definition | Time window used | Latest data timestamp | Warm-up needed |
|---|---|---|---|---|---|---|
| `zone_id` | `INTEGER` | `build_hourly_spine` | TLC pickup zone ID (`1–265`) | Static lookup (`dim_zones`) | Static | None |
| `pickup_hour` | `TIMESTAMP` | `build_hourly_spine` | Target wall-clock hour (`date_trunc('hour', pickup_at)`) | Target key ($t$) | Deterministic ($t$) | None |
| `trips` | `BIGINT` | `build_hourly_spine` | **Target variable** — validated pickup count (`0` on absent zone-hours) | Target ($t$) — **never a feature** | Target only | None |
| `borough` | `VARCHAR` | `build_hourly_spine` | Zone borough from `taxi_zone_lookup.csv` | Static lookup | Static | None |
| `service_zone` | `VARCHAR` | `build_hourly_spine` | Service zone from `taxi_zone_lookup.csv` | Static lookup | Static | None |
| `is_airport` | `TINYINT` | `build_hourly_spine` | `1` if `zone_id IN (1, 132, 138)` (EWR, JFK, LGA) | Static lookup | Static | None |
| `hour` | `TINYINT` | `add_calendar_features` | Hour of day (`0–23`) | Deterministic ($t$) | Deterministic ($t$) | None |
| `dayofweek` | `TINYINT` | `add_calendar_features` | `isodow(t) - 1` (`0=Mon .. 6=Sun`) | Deterministic ($t$) | Deterministic ($t$) | None |
| `is_weekend` | `TINYINT` | `add_calendar_features` | `1` if `dayofweek IN (5, 6)` | Deterministic ($t$) | Deterministic ($t$) | None |
| `day_of_month` | `TINYINT` | `add_calendar_features` | Calendar day (`1–31`) | Deterministic ($t$) | Deterministic ($t$) | None |
| `month` | `TINYINT` | `add_calendar_features` | Calendar month (`1–12`) | Deterministic ($t$) | Deterministic ($t$) | None |
| `week_of_year` | `TINYINT` | `add_calendar_features` | ISO week (`1–53`) | Deterministic ($t$) | Deterministic ($t$) | None |
| `hour_sin` | `FLOAT` | `add_calendar_features` | $\sin(2\pi \cdot \text{hour} / 24)$ | Deterministic ($t$) | Deterministic ($t$) | None |
| `hour_cos` | `FLOAT` | `add_calendar_features` | $\cos(2\pi \cdot \text{hour} / 24)$ | Deterministic ($t$) | Deterministic ($t$) | None |
| `dow_sin` | `FLOAT` | `add_calendar_features` | $\sin(2\pi \cdot \text{dayofweek} / 7)$ | Deterministic ($t$) | Deterministic ($t$) | None |
| `dow_cos` | `FLOAT` | `add_calendar_features` | $\cos(2\pi \cdot \text{dayofweek} / 7)$ | Deterministic ($t$) | Deterministic ($t$) | None |
| `is_dst_spring_forward` | `TINYINT` | `add_calendar_features` | `1` on US DST spring-forward date (2nd Sun in Mar) | Deterministic ($t$) | Deterministic ($t$) | None |
| `is_dst_fall_back` | `TINYINT` | `add_calendar_features` | `1` on US DST fall-back date (1st Sun in Nov) | Deterministic ($t$) | Deterministic ($t$) | None |
| `is_holiday` | `TINYINT` | `add_holiday_features` | `1` if `date(t)` is a US federal public holiday (incl. observed) | Deterministic ($t$) | Deterministic ($t$) | None |
| `is_holiday_eve` | `TINYINT` | `add_holiday_features` | `1` if `date(t) + 1 day` is a US federal public holiday | Deterministic calendar lookup (`t + 1d`) | Calendar rule only (no trips) | None |
| `is_day_after_holiday` | `TINYINT` | `add_holiday_features` | `1` if `date(t) - 1 day` is a US federal public holiday | Deterministic calendar lookup (`t - 1d`) | Calendar rule only (no trips) | None |
| `lag_168h_is_holiday` | `TINYINT` | `add_holiday_features` | `1` if `date(t - 168h)` is a US federal public holiday | Deterministic ($t - 168\text{h}$) | Deterministic ($t - 168\text{h} \le t_0$) | None |
| `lag_168h` | `FLOAT` | `add_lag_features` | `trips` at same zone 1 week prior (also seasonal-naive baseline) | $[t - 168\text{h}]$ | $t - 168\text{h} \le t_0$ | 168 h (7 d) |
| `lag_336h` | `FLOAT` | `add_lag_features` | `trips` at same zone 2 weeks prior | $[t - 336\text{h}]$ | $t - 336\text{h} \le t_0$ | 336 h (14 d) |
| `lag_504h` | `FLOAT` | `add_lag_features` | `trips` at same zone 3 weeks prior | $[t - 504\text{h}]$ | $t - 504\text{h} \le t_0$ | 504 h (21 d) |
| `lag_672h` | `FLOAT` | `add_lag_features` | `trips` at same zone 4 weeks prior | $[t - 672\text{h}]$ | $t - 672\text{h} \le t_0$ | 672 h (28 d) |
| `same_hod_dow_mean_4w` | `FLOAT` | `add_rolling_features` | Mean of `{lag_168h, lag_336h, lag_504h, lag_672h}` | $\{t-168, t-336, t-504, t-672\}$ | $t - 168\text{h} \le t_0$ | 672 h (28 d) |
| `same_hod_dow_median_4w` | `FLOAT` | `add_rolling_features` | Median of `{lag_168h, lag_336h, lag_504h, lag_672h}` | $\{t-168, t-336, t-504, t-672\}$ | $t - 168\text{h} \le t_0$ | 672 h (28 d) |
| `same_hod_dow_std_4w` | `FLOAT` | `add_rolling_features` | Sample std of `{lag_168h, lag_336h, lag_504h, lag_672h}` | $\{t-168, t-336, t-504, t-672\}$ | $t - 168\text{h} \le t_0$ | 672 h (28 d) |
| `rolling_mean_24h_lag168` | `FLOAT` | `add_rolling_features` | Mean of `trips` over 24 hours ending 1 week prior | $[t - 191\text{h},\, t - 168\text{h}]$ (24 rows) | $t - 168\text{h} \le t_0$ | 191 h |
| `rolling_mean_168h_lag168` | `FLOAT` | `add_rolling_features` | Mean of `trips` over 7 days ending 1 week prior | $[t - 335\text{h},\, t - 168\text{h}]$ (168 rows) | $t - 168\text{h} \le t_0$ | 335 h |
| `rolling_std_168h_lag168` | `FLOAT` | `add_rolling_features` | Sample std of `trips` over 7 days ending 1 week prior | $[t - 335\text{h},\, t - 168\text{h}]$ (168 rows) | $t - 168\text{h} \le t_0$ | 335 h |
| `rolling_max_168h_lag168` | `FLOAT` | `add_rolling_features` | Max of `trips` over 7 days ending 1 week prior | $[t - 335\text{h},\, t - 168\text{h}]$ (168 rows) | $t - 168\text{h} \le t_0$ | 335 h |
| `rolling_mean_672h_lag168` | `FLOAT` | `add_rolling_features` | Mean of `trips` over 28 days ending 1 week prior | $[t - 839\text{h},\, t - 168\text{h}]$ (672 rows) | $t - 168\text{h} \le t_0$ | 839 h (~35 d) |
| `trend_ratio_1w_vs_4w` | `FLOAT` | `add_rolling_features` | $\min\left(10,\, \frac{\text{rolling\_mean\_168h\_lag168} + 1}{\text{rolling\_mean\_672h\_lag168} + 1}\right)$ | $[t - 839\text{h},\, t - 168\text{h}]$ | $t - 168\text{h} \le t_0$ | 839 h (~35 d) |

## Decision

1. **Enforce a hard `t - 168h` floor on all demand-derived features** inside the global feature table.
   - `lag_1h` through `lag_167h` are **excluded** because they leak future trips for horizons $h > \text{lag}$ in a 168-hour global model.
   - Contemporaneous trip metrics (`revenue_*`, `avg_fare`, `avg_duration_min`, `occupied_vehicle_hours`, `trip_distance`, `do_zone_id`, `tip_amount`, `total_amount`) are **excluded**.
   - `zone_tier` is **excluded** from the global feature table and must be fit strictly on training rows $\le t_0$ inside each backtest fold.
2. **Require full windows for warm-up rows**: rolling features return `NULL` (not partial averages) until the window holds its full row count (`24`, `168`, or `672` hours).
3. **Keep holiday calendar flags strictly deterministic**: `is_holiday_eve` checks `date(t) + 1 day` against the public holiday schedule — a known calendar rule, never trip data.
4. **Automate leakage detection**: `tests/test_features_leakage.py` verifies truncation invariance over $[t_0 + 1\text{h}, t_0 + 168\text{h}]$ for every production feature function and the end-to-end Parquet/DuckDB build, and includes negative-control tests confirming the check **fails** on `lead(trips, 1)`, `lag(trips, 167)`, and rolling windows ending at `167 PRECEDING`.

## Impact and limitations

- First full midnight-aligned day with zero `NULL` values across all 35 columns is `2025-02-05 00:00` (`2025-02-04 23:00` is the exact earliest complete hour, giving `2,099,065` feature-ready rows out of `2,321,400` spine rows across 2025).
- Short-horizon responsiveness (`h = 1..24h`) is traded for simplicity, zero train/serve skew, and provable non-leakage across the full 7-day horizon.
- NYC TLC timestamps are naive local wall-clock time: `2025-03-09 02:00` (skipped by DST) is zero-filled on the contiguous spine, and `2025-11-02 01:00` (doubled fall-back hour) merges two hours into one row; `is_dst_spring_forward` and `is_dst_fall_back` mark both dates explicitly.
- In production, monthly TLC files arrive weeks after month-end; the `t - 168h` floor guarantees no leakage relative to origin $t_0$ in offline replay, not against real-world publication lag.
