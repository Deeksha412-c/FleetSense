"""Phase 2 zone-hour feature pipeline built in DuckDB over TLC Parquet files.

Every lag and rolling statistic at target hour ``t`` uses strictly observations
at or before ``t - 168 hours`` so that all features are known at forecast time
across the full 7-day (168-hour) horizon (PRD FR-2.01, NFR-03, AC-2.2).

Note: ``zone_tier`` is intentionally excluded from this global table because
it must be fit strictly on training rows <= each backtest fold's forecast origin.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
from pandas.tseries.holiday import USFederalHolidayCalendar

from fleetsense.config import DATA_DIR, DB_PATH, FEATURES_PATH, REPORTS_TABLES_DIR
from fleetsense.download import download_month, download_zones
from fleetsense.pipeline import SCHEMA, months_range
from fleetsense.validation import DEFAULT_MAX_QUARANTINE_RATE, validate_raw_trips

log = logging.getLogger("fleetsense")

AIRPORT_ZONE_IDS = (1, 132, 138)  # EWR, JFK, LGA
MAX_HORIZON_HOURS = 168
TREND_RATIO_CLIP = 10.0

_RAW_TO_TYPED_SQL = """
CREATE OR REPLACE TEMP TABLE _feat_raw AS
SELECT
    regexp_extract(filename, '(\\d{4}-\\d{2})\\.parquet$', 1) AS source_month,
    CAST(VendorID AS INTEGER) AS vendor_id,
    tpep_pickup_datetime AS pickup_at,
    tpep_dropoff_datetime AS dropoff_at,
    CAST(trip_distance AS DOUBLE) AS trip_distance,
    CAST(PULocationID AS INTEGER) AS pu_zone_id,
    CAST(DOLocationID AS INTEGER) AS do_zone_id,
    CAST(fare_amount AS DOUBLE) AS fare_amount
FROM read_parquet(?, filename = true, union_by_name = true)
"""

_VALID_FILTER_SQL = """
    pickup_at IS NOT NULL
    AND dropoff_at IS NOT NULL
    AND dropoff_at > pickup_at
    AND (source_month = '' OR strftime(pickup_at, '%Y-%m') = source_month)
    AND fare_amount >= 0
    AND trip_distance >= 0
    AND pu_zone_id IS NOT NULL
    AND pu_zone_id IN (SELECT zone_id FROM _feat_zones)
    AND do_zone_id IS NOT NULL
    AND do_zone_id IN (SELECT zone_id FROM _feat_zones)
"""


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the n-th (1-indexed) occurrence of ``weekday`` (Mon=0..Sun=6)."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def get_us_dst_dates(start_year: int, end_year: int) -> tuple[set[date], set[date]]:
    """Return ``(spring_forward_dates, fall_back_dates)`` for America/New_York."""
    if end_year < start_year:
        raise ValueError("end_year must be >= start_year")
    spring_forward = {_nth_weekday(y, 3, 6, 2) for y in range(start_year, end_year + 1)}
    fall_back = {_nth_weekday(y, 11, 6, 1) for y in range(start_year, end_year + 1)}
    return spring_forward, fall_back


def get_us_public_holidays(start_date: date, end_date: date) -> list[date]:
    """Return observed US federal public holiday dates in ``[start_date, end_date]``."""
    if end_date < start_date:
        raise ValueError("end_date must be >= start_date")
    cal = USFederalHolidayCalendar()
    idx = cal.holidays(start=start_date.isoformat(), end=end_date.isoformat())
    return sorted(ts.date() for ts in idx)


def build_hourly_spine(
    con: duckdb.DuckDBPyConnection,
    parquet_paths: Sequence[Path | str],
    zones_csv: Path | str,
    target_table: str = "feat_spine",
    start_hour: datetime | None = None,
    end_hour: datetime | None = None,
) -> dict[str, int]:
    """Read Parquet files via DuckDB, filter invalid trips, and build a zero-filled zone-hour spine."""
    paths = [str(Path(p)) for p in parquet_paths]
    if not paths:
        raise ValueError("parquet_paths must not be empty")

    for p in paths:
        sample = con.execute("SELECT * FROM read_parquet(?) LIMIT 1000", [p]).df()
        SCHEMA.validate(sample)

    airport_sql = ", ".join(str(z) for z in AIRPORT_ZONE_IDS)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _feat_zones AS
        SELECT
            CAST(LocationID AS INTEGER) AS zone_id,
            CAST(Borough AS VARCHAR) AS borough,
            CAST(service_zone AS VARCHAR) AS service_zone,
            CAST(LocationID IN ({airport_sql}) AS TINYINT) AS is_airport
        FROM read_csv_auto(?)
        """,
        [str(zones_csv)],
    )

    con.execute(_RAW_TO_TYPED_SQL, [paths])
    rows_in = con.execute("SELECT count(*) FROM _feat_raw").fetchone()[0]
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _feat_valid_hourly AS
        SELECT
            pu_zone_id AS zone_id,
            date_trunc('hour', pickup_at) AS pickup_hour,
            count(*)::BIGINT AS trips
        FROM _feat_raw
        WHERE {_VALID_FILTER_SQL}
        GROUP BY 1, 2
        """
    )
    rows_valid = con.execute(
        "SELECT coalesce(sum(trips), 0)::BIGINT FROM _feat_valid_hourly"
    ).fetchone()[0]
    rows_quarantined = rows_in - rows_valid

    if start_hour is None or end_hour is None:
        bounds = con.execute(
            "SELECT min(pickup_hour), max(pickup_hour) FROM _feat_valid_hourly"
        ).fetchone()
        if bounds[0] is None:
            raise ValueError("No valid trip records found after validation filtering")
        min_hour = start_hour or bounds[0]
        max_hour = end_hour or bounds[1]
    else:
        min_hour, max_hour = start_hour, end_hour

    if max_hour < min_hour:
        raise ValueError("end_hour must be >= start_hour")

    con.execute(
        f"""
        CREATE OR REPLACE TABLE {target_table} AS
        WITH hours AS (
            SELECT CAST(h AS TIMESTAMP) AS pickup_hour
            FROM generate_series(
                date_trunc('hour', CAST(? AS TIMESTAMP)),
                date_trunc('hour', CAST(? AS TIMESTAMP)),
                INTERVAL 1 HOUR
            ) AS t(h)
        )
        SELECT
            z.zone_id,
            h.pickup_hour,
            coalesce(v.trips, 0)::BIGINT AS trips,
            z.borough,
            z.service_zone,
            z.is_airport
        FROM _feat_zones z
        CROSS JOIN hours h
        LEFT JOIN _feat_valid_hourly v
            ON z.zone_id = v.zone_id AND h.pickup_hour = v.pickup_hour
        ORDER BY z.zone_id, h.pickup_hour
        """,
        [min_hour, max_hour],
    )
    spine_rows = con.execute(f"SELECT count(*) FROM {target_table}").fetchone()[0]
    return {
        "rows_in": int(rows_in),
        "rows_valid": int(rows_valid),
        "rows_quarantined": int(rows_quarantined),
        "spine_rows": int(spine_rows),
    }


def add_calendar_features(
    con: duckdb.DuckDBPyConnection,
    source_table: str,
    target_table: str,
) -> str:
    """Add deterministic calendar, cyclical, and US DST date flags."""
    bounds = con.execute(
        f"SELECT min(CAST(pickup_hour AS DATE)), max(CAST(pickup_hour AS DATE)) FROM {source_table}"
    ).fetchone()
    if bounds[0] is None:
        raise ValueError(f"{source_table} is empty")
    spring_dates, fall_dates = get_us_dst_dates(bounds[0].year, bounds[1].year)

    con.execute("CREATE OR REPLACE TEMP TABLE _feat_dst_spring (d DATE)")
    con.execute("CREATE OR REPLACE TEMP TABLE _feat_dst_fall (d DATE)")
    if spring_dates:
        con.executemany(
            "INSERT INTO _feat_dst_spring VALUES (?)", [(d,) for d in sorted(spring_dates)]
        )
    if fall_dates:
        con.executemany(
            "INSERT INTO _feat_dst_fall VALUES (?)", [(d,) for d in sorted(fall_dates)]
        )

    two_pi_24 = 2.0 * math.pi / 24.0
    two_pi_7 = 2.0 * math.pi / 7.0
    con.execute(
        f"""
        CREATE OR REPLACE TABLE {target_table} AS
        SELECT
            s.*,
            CAST(hour(s.pickup_hour) AS TINYINT) AS hour,
            CAST(isodow(s.pickup_hour) - 1 AS TINYINT) AS dayofweek,
            CAST(isodow(s.pickup_hour) IN (6, 7) AS TINYINT) AS is_weekend,
            CAST(day(s.pickup_hour) AS TINYINT) AS day_of_month,
            CAST(month(s.pickup_hour) AS TINYINT) AS month,
            CAST(week(s.pickup_hour) AS TINYINT) AS week_of_year,
            CAST(sin(hour(s.pickup_hour) * {two_pi_24!r}) AS FLOAT) AS hour_sin,
            CAST(cos(hour(s.pickup_hour) * {two_pi_24!r}) AS FLOAT) AS hour_cos,
            CAST(sin((isodow(s.pickup_hour) - 1) * {two_pi_7!r}) AS FLOAT) AS dow_sin,
            CAST(cos((isodow(s.pickup_hour) - 1) * {two_pi_7!r}) AS FLOAT) AS dow_cos,
            CAST(sp.d IS NOT NULL AS TINYINT) AS is_dst_spring_forward,
            CAST(fa.d IS NOT NULL AS TINYINT) AS is_dst_fall_back
        FROM {source_table} s
        LEFT JOIN _feat_dst_spring sp ON CAST(s.pickup_hour AS DATE) = sp.d
        LEFT JOIN _feat_dst_fall fa ON CAST(s.pickup_hour AS DATE) = fa.d
        ORDER BY s.zone_id, s.pickup_hour
        """
    )
    return target_table


def add_holiday_features(
    con: duckdb.DuckDBPyConnection,
    source_table: str,
    target_table: str,
) -> str:
    """Add US federal public-holiday flags for target date, eve, day-after, and t - 168h."""
    bounds = con.execute(
        f"SELECT min(CAST(pickup_hour AS DATE)), max(CAST(pickup_hour AS DATE)) FROM {source_table}"
    ).fetchone()
    if bounds[0] is None:
        raise ValueError(f"{source_table} is empty")
    holidays = get_us_public_holidays(
        bounds[0] - timedelta(days=8),
        bounds[1] + timedelta(days=1),
    )
    con.execute("CREATE OR REPLACE TEMP TABLE _feat_holidays (d DATE PRIMARY KEY)")
    if holidays:
        con.executemany("INSERT INTO _feat_holidays VALUES (?)", [(d,) for d in holidays])

    con.execute(
        f"""
        CREATE OR REPLACE TABLE {target_table} AS
        SELECT
            s.*,
            CAST(h0.d IS NOT NULL AS TINYINT) AS is_holiday,
            CAST(he.d IS NOT NULL AS TINYINT) AS is_holiday_eve,
            CAST(ha.d IS NOT NULL AS TINYINT) AS is_day_after_holiday,
            CAST(hl.d IS NOT NULL AS TINYINT) AS lag_168h_is_holiday
        FROM {source_table} s
        LEFT JOIN _feat_holidays h0 ON CAST(s.pickup_hour AS DATE) = h0.d
        LEFT JOIN _feat_holidays he ON CAST(s.pickup_hour AS DATE) + INTERVAL 1 DAY = he.d
        LEFT JOIN _feat_holidays ha ON CAST(s.pickup_hour AS DATE) - INTERVAL 1 DAY = ha.d
        LEFT JOIN _feat_holidays hl ON CAST(s.pickup_hour - INTERVAL 168 HOUR AS DATE) = hl.d
        ORDER BY s.zone_id, s.pickup_hour
        """
    )
    return target_table


def add_lag_features(
    con: duckdb.DuckDBPyConnection,
    source_table: str,
    target_table: str,
) -> str:
    """Add weekly demand lags >= 168h so every lag is known at 7-day forecast origin."""
    con.execute(
        f"""
        CREATE OR REPLACE TABLE {target_table} AS
        SELECT
            s.*,
            CAST(lag(s.trips, 168) OVER w AS FLOAT) AS lag_168h,
            CAST(lag(s.trips, 336) OVER w AS FLOAT) AS lag_336h,
            CAST(lag(s.trips, 504) OVER w AS FLOAT) AS lag_504h,
            CAST(lag(s.trips, 672) OVER w AS FLOAT) AS lag_672h
        FROM {source_table} s
        WINDOW w AS (PARTITION BY s.zone_id ORDER BY s.pickup_hour)
        ORDER BY s.zone_id, s.pickup_hour
        """
    )
    return target_table


def add_rolling_features(
    con: duckdb.DuckDBPyConnection,
    source_table: str,
    target_table: str,
) -> str:
    """Add rolling and same-slot summary features anchored strictly at <= t - 168h."""
    con.execute(
        f"""
        CREATE OR REPLACE TABLE {target_table} AS
        WITH base AS (
            SELECT
                s.*,
                CASE
                    WHEN s.lag_168h IS NOT NULL AND s.lag_336h IS NOT NULL
                     AND s.lag_504h IS NOT NULL AND s.lag_672h IS NOT NULL
                    THEN CAST((s.lag_168h + s.lag_336h + s.lag_504h + s.lag_672h) / 4.0 AS FLOAT)
                END AS same_hod_dow_mean_4w,
                CASE
                    WHEN s.lag_168h IS NOT NULL AND s.lag_336h IS NOT NULL
                     AND s.lag_504h IS NOT NULL AND s.lag_672h IS NOT NULL
                    THEN CAST(
                        list_median([s.lag_168h, s.lag_336h, s.lag_504h, s.lag_672h]) AS FLOAT
                    )
                END AS same_hod_dow_median_4w,
                CASE
                    WHEN count(s.trips) OVER w24 = 24
                    THEN CAST(avg(s.trips) OVER w24 AS FLOAT)
                END AS rolling_mean_24h_lag168,
                CASE
                    WHEN count(s.trips) OVER w168 = 168
                    THEN CAST(avg(s.trips) OVER w168 AS FLOAT)
                END AS rolling_mean_168h_lag168,
                CASE
                    WHEN count(s.trips) OVER w168 = 168
                    THEN CAST(stddev_samp(s.trips) OVER w168 AS FLOAT)
                END AS rolling_std_168h_lag168,
                CASE
                    WHEN count(s.trips) OVER w168 = 168
                    THEN CAST(max(s.trips) OVER w168 AS FLOAT)
                END AS rolling_max_168h_lag168,
                CASE
                    WHEN count(s.trips) OVER w672 = 672
                    THEN CAST(avg(s.trips) OVER w672 AS FLOAT)
                END AS rolling_mean_672h_lag168
            FROM {source_table} s
            WINDOW
                w24 AS (
                    PARTITION BY s.zone_id ORDER BY s.pickup_hour
                    ROWS BETWEEN 191 PRECEDING AND 168 PRECEDING
                ),
                w168 AS (
                    PARTITION BY s.zone_id ORDER BY s.pickup_hour
                    ROWS BETWEEN 335 PRECEDING AND 168 PRECEDING
                ),
                w672 AS (
                    PARTITION BY s.zone_id ORDER BY s.pickup_hour
                    ROWS BETWEEN 839 PRECEDING AND 168 PRECEDING
                )
        )
        SELECT
            b.*,
            CASE
                WHEN b.same_hod_dow_mean_4w IS NOT NULL
                THEN CAST(
                    sqrt((
                        pow(b.lag_168h - b.same_hod_dow_mean_4w, 2)
                        + pow(b.lag_336h - b.same_hod_dow_mean_4w, 2)
                        + pow(b.lag_504h - b.same_hod_dow_mean_4w, 2)
                        + pow(b.lag_672h - b.same_hod_dow_mean_4w, 2)
                    ) / 3.0) AS FLOAT
                )
            END AS same_hod_dow_std_4w,
            CASE
                WHEN b.rolling_mean_168h_lag168 IS NOT NULL
                 AND b.rolling_mean_672h_lag168 IS NOT NULL
                THEN CAST(
                    least(
                        {TREND_RATIO_CLIP!r},
                        (b.rolling_mean_168h_lag168 + 1.0) / (b.rolling_mean_672h_lag168 + 1.0)
                    ) AS FLOAT
                )
            END AS trend_ratio_1w_vs_4w
        FROM base b
        ORDER BY b.zone_id, b.pickup_hour
        """
    )
    return target_table


def build_feature_table(
    parquet_paths: Sequence[Path | str],
    zones_csv: Path | str,
    out_parquet: Path | str = FEATURES_PATH,
    db_path: Path | str | None = DB_PATH,
    table_name: str = "feature_table",
    drop_warmup: bool = False,
    start_hour: datetime | None = None,
    end_hour: datetime | None = None,
    max_quarantine_rate: float = DEFAULT_MAX_QUARANTINE_RATE,
    validation_summary_csv: Path | str | None = None,
) -> dict[str, int | float]:
    """Validate raw Parquet files, then build the zone-hour feature table via DuckDB."""
    t0 = time.perf_counter()
    # Hard data-quality gate: quarantines failing rows and stops pipeline on failure
    val_result = validate_raw_trips(
        parquet_paths=parquet_paths,
        zones_csv=zones_csv,
        db_path=db_path,
        max_quarantine_rate=max_quarantine_rate,
        step="validate_before_features",
        summary_csv=validation_summary_csv,
    )
    log.info(
        "validation_passed source=%s rows_in=%d rows_out=%d rows_quarantined=%d rate=%.4f",
        val_result["source_month"],
        val_result["rows_in"],
        val_result["rows_out"],
        val_result["rows_quarantined"],
        val_result["quarantine_rate"],
    )

    con = duckdb.connect()
    try:
        stats = build_hourly_spine(
            con,
            parquet_paths=parquet_paths,
            zones_csv=zones_csv,
            target_table="_feat_spine",
            start_hour=start_hour,
            end_hour=end_hour,
        )
        add_calendar_features(con, "_feat_spine", "_feat_cal")
        add_holiday_features(con, "_feat_cal", "_feat_hol")
        add_lag_features(con, "_feat_hol", "_feat_lag")
        add_rolling_features(con, "_feat_lag", "_feat_all")

        if drop_warmup:
            con.execute(
                f"""
                CREATE OR REPLACE TABLE {table_name} AS
                SELECT * FROM _feat_all
                WHERE rolling_mean_672h_lag168 IS NOT NULL
                ORDER BY zone_id, pickup_hour
                """
            )
        else:
            con.execute(
                f"""
                CREATE OR REPLACE TABLE {table_name} AS
                SELECT * FROM _feat_all
                ORDER BY zone_id, pickup_hour
                """
            )

        feature_rows = con.execute(f"SELECT count(*) FROM {table_name}").fetchone()[0]
        feature_ready_rows = con.execute(
            f"SELECT count(*) FROM {table_name} WHERE rolling_mean_672h_lag168 IS NOT NULL"
        ).fetchone()[0]

        out_path = Path(out_parquet)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        con.execute(
            f"COPY {table_name} TO '{out_path.as_posix()}' "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
    finally:
        con.close()

    if db_path is not None:
        db = Path(db_path)
        db.parent.mkdir(parents=True, exist_ok=True)
        dcon = duckdb.connect(str(db))
        try:
            dcon.execute(
                f"CREATE OR REPLACE TABLE {table_name} AS "
                "SELECT * FROM read_parquet(?)",
                [str(out_path)],
            )
        finally:
            dcon.close()

    elapsed = time.perf_counter() - t0
    return {
        **stats,
        "feature_rows": int(feature_rows),
        "feature_ready_rows": int(feature_ready_rows),
        "elapsed_seconds": round(elapsed, 2),
    }


def _resolve_inputs(months: list[str], download_missing: bool) -> tuple[list[Path], Path]:
    zones_csv = DATA_DIR / "taxi_zone_lookup.csv"
    if not zones_csv.exists():
        if not download_missing:
            raise FileNotFoundError(f"Missing {zones_csv}; run download or omit --no-download")
        zones_csv = download_zones()

    parquet_paths: list[Path] = []
    for month in months:
        p = DATA_DIR / f"yellow_tripdata_{month}.parquet"
        if not p.exists():
            if not download_missing:
                raise FileNotFoundError(f"Missing {p}; run download or omit --no-download")
            p = download_month(month)
        parquet_paths.append(p)
    return parquet_paths, zones_csv


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description="Build zone-hour features from Parquet via DuckDB")
    ap.add_argument("--month", help="build features for a single month, e.g. 2025-01")
    ap.add_argument("--start", default="2025-01", help="start month (YYYY-MM)")
    ap.add_argument("--count", type=int, default=12, help="number of months from --start")
    ap.add_argument("--out", default=str(FEATURES_PATH), help="output Parquet path")
    ap.add_argument("--db", default=str(DB_PATH), help="DuckDB path to materialize feature_table")
    ap.add_argument("--no-db", action="store_true", help="skip writing to DuckDB")
    ap.add_argument("--drop-warmup", action="store_true", help="drop rows with incomplete 4w windows")
    ap.add_argument("--no-download", action="store_true", help="fail if raw files are not local")
    ap.add_argument(
        "--max-quarantine-rate",
        type=float,
        default=DEFAULT_MAX_QUARANTINE_RATE,
        help="stop pipeline if quarantined row share exceeds this limit",
    )
    args = ap.parse_args()

    months = [args.month] if args.month else months_range(args.start, args.count)
    parquet_paths, zones_csv = _resolve_inputs(months, download_missing=not args.no_download)

    summary = build_feature_table(
        parquet_paths=parquet_paths,
        zones_csv=zones_csv,
        out_parquet=args.out,
        db_path=None if args.no_db else args.db,
        drop_warmup=args.drop_warmup,
        max_quarantine_rate=args.max_quarantine_rate,
        validation_summary_csv=REPORTS_TABLES_DIR / "validation_quarantine_summary.csv",
    )
    log.info("features_built %s", summary)
    print(
        f"Features ({len(months)} months) | rows_in: {summary['rows_in']} | "
        f"valid: {summary['rows_valid']} | quarantined: {summary['rows_quarantined']} | "
        f"spine: {summary['feature_rows']} | ready (no NULLs): {summary['feature_ready_rows']} | "
        f"time: {summary['elapsed_seconds']}s"
    )
    print(f"Wrote Parquet: {args.out}")
    if not args.no_db:
        print(f"Wrote DuckDB table: feature_table in {args.db}")


if __name__ == "__main__":
    main()
