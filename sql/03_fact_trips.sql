-- Fact view over validated trips. METRIC DEFINITIONS LIVE HERE, ONCE.
--   revenue_incl_extras = total_amount - tip_amount  (fare + tolls + surcharges, excl. tips)
--   revenue_base        = fare_amount                (metered fare only)
--   extras_diff         = revenue_incl_extras - revenue_base   (CR-1)
--   duration_min        = minutes from pickup to drop-off
CREATE OR REPLACE VIEW fact_trips AS
SELECT
  source_month,
  pickup_at,
  date_trunc('hour', pickup_at)                         AS pickup_hour,
  pu_zone_id,
  do_zone_id,
  trip_distance,
  fare_amount                                           AS revenue_base,
  total_amount - tip_amount                             AS revenue_incl_extras,
  (total_amount - tip_amount) - fare_amount             AS extras_diff,
  date_diff('second', pickup_at, dropoff_at) / 60.0     AS duration_min
FROM trips_clean;