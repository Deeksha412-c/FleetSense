-- Calendar dimension: one row per date covered by the loaded trips.
CREATE OR REPLACE TABLE dim_calendar AS
SELECT
  CAST(d AS DATE)               AS date,
  year(d)                       AS year,
  month(d)                      AS month,
  dayname(d)                    AS weekday,
  dayofweek(d) IN (0, 6)        AS is_weekend   -- DuckDB: Sunday = 0
FROM generate_series(
  (SELECT min(CAST(pickup_at AS DATE)) FROM trips_clean),
  (SELECT max(CAST(pickup_at AS DATE)) FROM trips_clean),
  INTERVAL 1 DAY) AS t(d);