\# Metric definitions



All metrics are computed once, in `sql/03\_fact\_trips.sql` (trip level) and

`sql/04\_hourly\_demand.sql` (zone-hour level). The dashboard and report read only from these.

Source: validated trips (`trips\_clean`), so quarantined rows are excluded everywhere.



| Metric | Definition | Where computed |

|---|---|---|

| Trips | Count of validated trips, attributed to the pickup zone and pickup hour | `hourly\_demand.trips` |

| Revenue | `total\_amount - tip\_amount`: metered fare plus tolls and surcharges, tips excluded | `fact\_trips.revenue\_incl\_extras` |

| Base revenue | `fare\_amount` (metered fare only) | `fact\_trips.revenue\_base` |

| Average fare | `sum(fare\_amount) / trips` (a weighted average, not an average of hourly averages) | dashboard, from `hourly\_demand` sums |

| Trip duration | Minutes from pickup to drop-off | `fact\_trips.duration\_min` |

| Utilisation proxy | Occupied vehicle-hours = `sum(duration\_min) / 60` per zone-hour | `hourly\_demand.occupied\_vehicle\_hours` |



\*\*Limitation:\*\* the TLC data has no fleet size or idle time, so true utilisation (occupied time divided

by available time) cannot be computed. The proxy measures how much vehicle time demand consumes

in a zone and hour, not what share of the fleet was busy.

