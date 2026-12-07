-- Zone dimension: one row per TLC taxi zone.
CREATE OR REPLACE TABLE dim_zones AS
SELECT location_id AS zone_id, borough, zone, service_zone
FROM zones;