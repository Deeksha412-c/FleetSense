-- Hourly demand per pickup zone. Hours with no trips have no row.
-- occupied_vehicle_hours = utilisation proxy: total trip minutes / 60.
CREATE OR REPLACE TABLE hourly_demand AS
SELECT
  pu_zone_id                                  AS zone_id,
  pickup_hour,
  count(*)                                    AS trips,
  sum(revenue_incl_extras)                    AS revenue_incl_extras,
  sum(revenue_base)                           AS revenue_base,
  sum(extras_diff)                            AS extras_diff,
  avg(revenue_base)                           AS avg_fare,
  avg(duration_min)                           AS avg_duration_min,
  sum(duration_min) / 60.0                    AS occupied_vehicle_hours
FROM fact_trips
GROUP BY 1, 2;