"""Shared synthetic data helpers for feature pipeline unit tests."""

from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import duckdb


def write_zones_csv(path: Path, zones: list[tuple[int, str, str, str]]) -> None:
    lines = ["LocationID,Borough,Zone,service_zone"]
    for z_id, borough, zone, sz in zones:
        lines.append(f"{z_id},{borough},{zone},{sz}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_trips_parquet(path: Path, rows: list[tuple]) -> None:
    con = duckdb.connect()
    try:
        con.execute(
            """
            CREATE TABLE t (
                VendorID INTEGER,
                tpep_pickup_datetime TIMESTAMP,
                tpep_dropoff_datetime TIMESTAMP,
                passenger_count INTEGER,
                trip_distance DOUBLE,
                PULocationID INTEGER,
                DOLocationID INTEGER,
                payment_type INTEGER,
                fare_amount DOUBLE,
                tolls_amount DOUBLE,
                tip_amount DOUBLE,
                total_amount DOUBLE
            )
            """
        )
        if rows:
            con.executemany(
                "INSERT INTO t VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
        con.execute(f"COPY t TO '{path.as_posix()}' (FORMAT PARQUET)")
    finally:
        con.close()


def make_spine_con(
    zone_id: int,
    start: datetime,
    n_hours: int,
    trips_fn: Callable[[int], int],
) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE spine (zone_id INTEGER, pickup_hour TIMESTAMP, trips BIGINT, "
        "borough VARCHAR, service_zone VARCHAR, is_airport TINYINT)"
    )
    rows = [
        (zone_id, start + timedelta(hours=i), int(trips_fn(i)), "Manhattan", "Yellow Zone", 0)
        for i in range(n_hours)
    ]
    con.executemany("INSERT INTO spine VALUES (?, ?, ?, ?, ?, ?)", rows)
    return con
