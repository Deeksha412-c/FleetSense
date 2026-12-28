"""Pre-feature data-quality validation, quarantine writer, and run logging.

Runs before the feature pipeline (PRD NFR-02, NFR-07):
1. Checks raw Parquet schema using Pandera (fails fast on missing columns).
2. Evaluates 6 row-level rules in DuckDB, writing every failing row into
   ``trips_quarantine`` with an explicit ``reason`` column (never dropped silently).
3. Verifies a sample of surviving rows against ``build_clean_trips_schema``.
4. Logs ``rows_in``, ``rows_out``, ``rows_quarantined``, ``quarantine_rate``, and
   ``status`` in ``validation_run_log``.
5. Stops the pipeline by raising ``DataQualityError`` on empty inputs, zero valid
   rows, reconciliation mismatches, or excessive quarantine rates.
"""

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pandera.pandas as pa

from fleetsense.config import DATA_DIR, DB_PATH, REPORTS_TABLES_DIR
from fleetsense.pipeline import REQUIRED, months_range

log = logging.getLogger("fleetsense")

DEFAULT_MAX_QUARANTINE_RATE = 0.25

# Structural contract checked on raw Parquet before staging.
# nullable=True so NULL timestamps/values are quarantined row-by-row with reasons.
RAW_TRIPS_SCHEMA = pa.DataFrameSchema(
    {col: pa.Column(required=True, nullable=True) for col in REQUIRED},
    strict=False,
)


def build_clean_trips_schema(valid_zone_ids: set[int]) -> pa.DataFrameSchema:
    """Return a Pandera schema enforcing the 5 core row-level rules on clean trips."""
    return pa.DataFrameSchema(
        {
            "pickup_at": pa.Column(nullable=False),
            "dropoff_at": pa.Column(nullable=False),
            "fare_amount": pa.Column(checks=pa.Check.ge(0.0), nullable=True),
            "trip_distance": pa.Column(checks=pa.Check.ge(0.0), nullable=True),
            "pu_zone_id": pa.Column(checks=pa.Check.isin(valid_zone_ids), nullable=False),
            "do_zone_id": pa.Column(checks=pa.Check.isin(valid_zone_ids), nullable=False),
        },
        checks=pa.Check(
            lambda df: (df["dropoff_at"] > df["pickup_at"]).all(),
            error="dropoff_at must be strictly after pickup_at",
        ),
        strict=False,
    )


class DataQualityError(RuntimeError):
    """Raised when pre-feature data-quality checks fail and must stop the pipeline."""


VALIDATION_DDL = """
CREATE TABLE IF NOT EXISTS trips_quarantine (
    source_month VARCHAR,
    vendor_id INTEGER,
    pickup_at TIMESTAMP,
    dropoff_at TIMESTAMP,
    passenger_count INTEGER,
    trip_distance DOUBLE,
    pu_zone_id INTEGER,
    do_zone_id INTEGER,
    payment_type INTEGER,
    fare_amount DOUBLE,
    tolls_amount DOUBLE,
    tip_amount DOUBLE,
    total_amount DOUBLE,
    reason VARCHAR
);
CREATE TABLE IF NOT EXISTS validation_run_log (
    run_at TIMESTAMP,
    step VARCHAR,
    source_month VARCHAR,
    rows_in BIGINT,
    rows_out BIGINT,
    rows_quarantined BIGINT,
    quarantine_rate DOUBLE,
    status VARCHAR,
    details VARCHAR
);
"""

_STAGE_SQL = """
CREATE OR REPLACE TEMP TABLE _val_staged AS
SELECT
    CASE
        WHEN raw_source_month <> '' THEN raw_source_month
        ELSE coalesce(strftime(pickup_at, '%Y-%m'), 'unknown')
    END AS source_month,
    vendor_id,
    pickup_at,
    dropoff_at,
    passenger_count,
    trip_distance,
    pu_zone_id,
    do_zone_id,
    payment_type,
    fare_amount,
    tolls_amount,
    tip_amount,
    total_amount,
    CASE
        WHEN pickup_at IS NULL OR dropoff_at IS NULL THEN 'NULL_TIMESTAMP'
        WHEN dropoff_at <= pickup_at THEN 'DROPOFF_NOT_AFTER_PICKUP'
        WHEN raw_source_month <> '' AND strftime(pickup_at, '%Y-%m') <> raw_source_month
            THEN 'PICKUP_OUTSIDE_MONTH'
        WHEN fare_amount < 0 THEN 'NEGATIVE_FARE'
        WHEN trip_distance < 0 THEN 'NEGATIVE_DISTANCE'
        WHEN pu_zone_id IS NULL OR pu_zone_id NOT IN (SELECT zone_id FROM _val_zones)
          OR do_zone_id IS NULL OR do_zone_id NOT IN (SELECT zone_id FROM _val_zones)
            THEN 'UNKNOWN_ZONE'
    END AS reason
FROM (
    SELECT
        regexp_extract(filename, '(\\d{4}-\\d{2})\\.parquet$', 1) AS raw_source_month,
        CAST(VendorID AS INTEGER) AS vendor_id,
        tpep_pickup_datetime AS pickup_at,
        tpep_dropoff_datetime AS dropoff_at,
        CAST(passenger_count AS INTEGER) AS passenger_count,
        CAST(trip_distance AS DOUBLE) AS trip_distance,
        CAST(PULocationID AS INTEGER) AS pu_zone_id,
        CAST(DOLocationID AS INTEGER) AS do_zone_id,
        CAST(payment_type AS INTEGER) AS payment_type,
        CAST(fare_amount AS DOUBLE) AS fare_amount,
        CAST(tolls_amount AS DOUBLE) AS tolls_amount,
        CAST(tip_amount AS DOUBLE) AS tip_amount,
        CAST(total_amount AS DOUBLE) AS total_amount
    FROM read_parquet(?, filename = true, union_by_name = true)
)
"""


def _extract_month_label(paths: list[str]) -> str:
    months = sorted(
        {
            m.group(1)
            for p in paths
            if (m := re.search(r"(\d{4}-\d{2})\.parquet$", p)) is not None
        }
    )
    if not months:
        return "custom"
    if len(months) == 1:
        return months[0]
    return f"{months[0]}..{months[-1]}"


def _record_run_log(
    con: duckdb.DuckDBPyConnection,
    step: str,
    source_month: str,
    rows_in: int,
    rows_out: int,
    rows_quarantined: int,
    status: str,
    details: str,
) -> None:
    rate = (rows_quarantined / rows_in) if rows_in > 0 else 0.0
    con.execute(
        "INSERT INTO validation_run_log VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            datetime.now(UTC).replace(tzinfo=None),
            step,
            source_month,
            rows_in,
            rows_out,
            rows_quarantined,
            rate,
            status,
            details,
        ],
    )


def validate_raw_trips(
    parquet_paths: Sequence[Path | str],
    zones_csv: Path | str,
    db_path: Path | str | None = DB_PATH,
    max_quarantine_rate: float = DEFAULT_MAX_QUARANTINE_RATE,
    step: str = "validate_before_features",
    summary_csv: Path | str | None = None,
) -> dict[str, Any]:
    """Validate raw TLC Parquet files, quarantine failures with reasons, and log counts."""
    paths = [str(Path(p)) for p in parquet_paths]
    if not paths:
        raise DataQualityError("No Parquet files provided for validation.")
    if not (0.0 <= max_quarantine_rate <= 1.0):
        raise ValueError("max_quarantine_rate must be between 0.0 and 1.0")

    source_label = _extract_month_label(paths)
    con = duckdb.connect(str(db_path)) if db_path is not None else duckdb.connect()
    try:
        con.execute(VALIDATION_DDL)

        # 1. Pandera schema check on raw files (hard stop before staging)
        for p in paths:
            try:
                sample = con.execute("SELECT * FROM read_parquet(?) LIMIT 1000", [p]).df()
                RAW_TRIPS_SCHEMA.validate(sample)
            except Exception as exc:
                msg = f"Schema validation failed for {p}: {exc}"
                _record_run_log(con, step, source_label, 0, 0, 0, "FAILED", msg)
                raise DataQualityError(msg) from exc

        # 2. Load zone lookup and stage + classify every row with a quarantine reason
        con.execute(
            "CREATE OR REPLACE TEMP TABLE _val_zones AS "
            "SELECT CAST(LocationID AS INTEGER) AS zone_id FROM read_csv_auto(?)",
            [str(zones_csv)],
        )
        valid_zone_ids = {
            int(r[0]) for r in con.execute("SELECT zone_id FROM _val_zones").fetchall()
        }
        con.execute(_STAGE_SQL, [paths])

        rows_in = int(con.execute("SELECT count(*) FROM _val_staged").fetchone()[0])
        rows_out = int(
            con.execute("SELECT count(*) FROM _val_staged WHERE reason IS NULL").fetchone()[0]
        )
        rows_quarantined = int(
            con.execute("SELECT count(*) FROM _val_staged WHERE reason IS NOT NULL").fetchone()[0]
        )

        # 3. Persist quarantined rows (idempotent per source_month)
        months_present = [
            r[0]
            for r in con.execute(
                "SELECT DISTINCT source_month FROM _val_staged ORDER BY 1"
            ).fetchall()
        ]
        con.execute("BEGIN")
        try:
            for m in months_present:
                con.execute("DELETE FROM trips_quarantine WHERE source_month = ?", [m])
            con.execute(
                """
                INSERT INTO trips_quarantine
                SELECT
                    source_month, vendor_id, pickup_at, dropoff_at, passenger_count,
                    trip_distance, pu_zone_id, do_zone_id, payment_type,
                    fare_amount, tolls_amount, tip_amount, total_amount, reason
                FROM _val_staged
                WHERE reason IS NOT NULL
                """
            )
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise

        reason_rows = con.execute(
            """
            SELECT reason, count(*)::BIGINT AS count
            FROM _val_staged
            WHERE reason IS NOT NULL
            GROUP BY reason
            ORDER BY count DESC
            """
        ).fetchall()
        reasons = {str(r[0]): int(r[1]) for r in reason_rows}
        quarantine_rate = (rows_quarantined / rows_in) if rows_in > 0 else 0.0

        # 4. Enforce hard-stop gates (always log FAILED before raising)
        failure_msg = None
        if rows_in == 0:
            failure_msg = "Input Parquet files contain 0 rows."
        elif rows_in != rows_out + rows_quarantined:
            failure_msg = (
                f"Reconciliation failed: rows_in ({rows_in}) != "
                f"rows_out ({rows_out}) + rows_quarantined ({rows_quarantined})."
            )
        elif rows_out == 0:
            failure_msg = f"All {rows_in} rows failed validation; reasons={reasons}"
        elif quarantine_rate > max_quarantine_rate:
            failure_msg = (
                f"Quarantine rate {quarantine_rate:.2%} exceeds limit "
                f"{max_quarantine_rate:.2%}; reasons={reasons}"
            )

        if failure_msg is not None:
            _record_run_log(
                con, step, source_label, rows_in, rows_out, rows_quarantined, "FAILED", failure_msg
            )
            raise DataQualityError(failure_msg)

        # 5. Defense-in-depth Pandera check on surviving valid rows
        try:
            clean_sample = con.execute(
                """
                SELECT pickup_at, dropoff_at, fare_amount, trip_distance, pu_zone_id, do_zone_id
                FROM _val_staged
                WHERE reason IS NULL
                LIMIT 1000
                """
            ).df()
            build_clean_trips_schema(valid_zone_ids).validate(clean_sample)
        except Exception as exc:
            msg = f"Post-filter clean-row schema check failed: {exc}"
            _record_run_log(
                con, step, source_label, rows_in, rows_out, rows_quarantined, "FAILED", msg
            )
            raise DataQualityError(msg) from exc

        details = ", ".join(f"{k}={v}" for k, v in reasons.items()) or "no quarantined rows"
        _record_run_log(
            con, step, source_label, rows_in, rows_out, rows_quarantined, "PASSED", details
        )

        if summary_csv is not None:
            out_csv = Path(summary_csv)
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            df_summary = pd.DataFrame(
                [
                    {
                        "source_month": source_label,
                        "reason": reason,
                        "count": count,
                        "pct_of_rows_in": round(100.0 * count / rows_in, 4),
                    }
                    for reason, count in reason_rows
                ]
            )
            df_summary.to_csv(out_csv, index=False)

        return {
            "source_month": source_label,
            "rows_in": rows_in,
            "rows_out": rows_out,
            "rows_quarantined": rows_quarantined,
            "quarantine_rate": round(quarantine_rate, 6),
            "status": "PASSED",
            "reasons": reasons,
        }
    finally:
        con.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description="Validate raw TLC Parquet files before features")
    ap.add_argument("--month", help="validate a single month, e.g. 2025-01")
    ap.add_argument("--start", default="2025-01", help="start month (YYYY-MM)")
    ap.add_argument("--count", type=int, default=12, help="number of months from --start")
    ap.add_argument("--db", default=str(DB_PATH), help="DuckDB path for quarantine & run log")
    ap.add_argument(
        "--max-quarantine-rate",
        type=float,
        default=DEFAULT_MAX_QUARANTINE_RATE,
        help="fail if quarantined share exceeds this threshold",
    )
    ap.add_argument(
        "--summary-csv",
        default=str(REPORTS_TABLES_DIR / "validation_quarantine_summary.csv"),
        help="CSV path for quarantine reason breakdown",
    )
    args = ap.parse_args()

    months = [args.month] if args.month else months_range(args.start, args.count)
    zones_csv = DATA_DIR / "taxi_zone_lookup.csv"
    parquet_paths = [DATA_DIR / f"yellow_tripdata_{m}.parquet" for m in months]
    missing = [str(p) for p in [zones_csv, *parquet_paths] if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing raw files: {missing}")

    result = validate_raw_trips(
        parquet_paths=parquet_paths,
        zones_csv=zones_csv,
        db_path=args.db,
        max_quarantine_rate=args.max_quarantine_rate,
        summary_csv=args.summary_csv,
    )
    print(
        f"Validation {result['status']} ({result['source_month']}) | "
        f"rows_in: {result['rows_in']} | rows_out: {result['rows_out']} | "
        f"quarantined: {result['rows_quarantined']} ({result['quarantine_rate']:.2%})"
    )
    for reason, cnt in result["reasons"].items():
        print(f"  {reason}: {cnt}")
    print(f"Wrote quarantine summary: {args.summary_csv}")


if __name__ == "__main__":
    main()
