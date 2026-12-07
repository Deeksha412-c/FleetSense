from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fleetsense.config import DB_PATH  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"

PER_DAY = "sum(trips) / count(DISTINCT CAST(pickup_hour AS DATE))"

QUERIES = {
    "by_hour": f"SELECT hour(pickup_hour) AS hour, {PER_DAY} AS trips_per_day "
               "FROM hourly_demand GROUP BY 1 ORDER BY 1",
    "by_weekday": f"SELECT isodow(pickup_hour) AS d, any_value(dayname(pickup_hour)) AS weekday, "
                  f"{PER_DAY} AS trips_per_day FROM hourly_demand GROUP BY 1 ORDER BY 1",
    "by_month": f"SELECT strftime(pickup_hour, '%Y-%m') AS month, {PER_DAY} AS trips_per_day, "
                "sum(trips) AS trips FROM hourly_demand GROUP BY 1 ORDER BY 1",
    "top_zones": "SELECT z.zone_id, z.zone, z.borough, sum(h.trips) AS trips FROM hourly_demand h "
                 "JOIN dim_zones z USING (zone_id) GROUP BY 1, 2, 3 ORDER BY trips DESC LIMIT 10",
    "bottom_zones": "SELECT z.zone_id, z.zone, z.borough, sum(h.trips) AS trips FROM hourly_demand h "
                    "JOIN dim_zones z USING (zone_id) GROUP BY 1, 2, 3 ORDER BY trips ASC LIMIT 10",
    "cr1_top_zones": "SELECT z.zone, z.borough, round(sum(h.extras_diff), 0) AS difference "
                     "FROM hourly_demand h JOIN dim_zones z USING (zone_id) "
                     "GROUP BY 1, 2 ORDER BY difference DESC LIMIT 15",
    "quarantine_reasons": "SELECT reason, count(*) AS n, "
                          "round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS pct "
                          "FROM trips_quarantine GROUP BY 1 ORDER BY 2 DESC",
    "anomalies_in_clean_data": """
        SELECT
          count(*) FILTER (WHERE duration_min > 180)   AS duration_over_3h,
          count(*) FILTER (WHERE duration_min < 1)     AS duration_under_1min,
          count(*) FILTER (WHERE trip_distance = 0)    AS zero_distance,
          count(*) FILTER (WHERE trip_distance > 100)  AS distance_over_100mi,
          count(*) FILTER (WHERE revenue_base > 500)   AS fare_over_500,
          count(*)                                     AS total_clean_trips
        FROM fact_trips""",
    "zones_without_trips": "SELECT (SELECT count(*) FROM dim_zones) AS zones_total, "
                           "(SELECT count(DISTINCT zone_id) FROM hourly_demand) AS zones_with_trips",
}


def bar(df, x, y, title, fname, horizontal=False, ylabel=None):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    (ax.barh if horizontal else ax.bar)(df[x], df[y])
    if horizontal:
        ax.invert_yaxis()
    ax.set_title(title)
    (ax.set_xlabel if horizontal else ax.set_ylabel)(ylabel or y)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH), read_only=True)
    t = {name: con.execute(sql).df() for name, sql in QUERIES.items()}
    for name, df in t.items():
        df.to_csv(TAB / f"{name}.csv", index=False)
        print(f"\n== {name} ==\n{df.to_string(index=False)}")

    bar(t["by_hour"], "hour", "trips_per_day", "Average trips per day by hour of day", "01_hour.png")
    bar(t["by_weekday"], "weekday", "trips_per_day", "Average trips per day by weekday", "02_weekday.png")
    bar(t["by_month"], "month", "trips_per_day", "Average trips per day by month, 2025", "03_month.png")
    bar(t["top_zones"], "trips", "zone", "Top 10 pickup zones by trips", "04_top_zones.png", True, "trips")
    bar(t["bottom_zones"], "trips", "zone", "Bottom 10 pickup zones (with at least 1 trip)",
        "05_bottom_zones.png", True, "trips")
    bar(t["cr1_top_zones"].head(10), "difference", "zone",
        "Tolls and surcharges per zone: top 10 ($)", "06_cr1.png", True, "difference ($)")


if __name__ == "__main__":
    main()