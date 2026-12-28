"""Time-based rolling-origin split definitions and fold-scoped segmentation helpers.

Matches ``docs/technical-design.md`` Section 4.2 (PRD FR-2.04, NFR-03):
four expanding-window Mon-Sun folds (168h each) plus one locked final holdout.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import duckdb

HOURS_PER_YEAR = 8760.0
SPECIAL_ZONE_IDS = (264, 265)  # Unknown / Outside of NYC


@dataclass(frozen=True)
class Fold:
    fold_id: str
    train_start: datetime
    origin: datetime
    eval_start: datetime
    eval_end: datetime
    note: str = ""


DEFAULT_FOLDS: tuple[Fold, ...] = (
    Fold(
        fold_id="fold_1",
        train_start=datetime(2025, 2, 5, 0, 0),
        origin=datetime(2025, 8, 31, 23, 0),
        eval_start=datetime(2025, 9, 1, 0, 0),
        eval_end=datetime(2025, 9, 7, 23, 0),
        note="Includes Labor Day (Mon 2025-09-01)",
    ),
    Fold(
        fold_id="fold_2",
        train_start=datetime(2025, 2, 5, 0, 0),
        origin=datetime(2025, 10, 5, 23, 0),
        eval_start=datetime(2025, 10, 6, 0, 0),
        eval_end=datetime(2025, 10, 12, 23, 0),
        note="Regular autumn week",
    ),
    Fold(
        fold_id="fold_3",
        train_start=datetime(2025, 2, 5, 0, 0),
        origin=datetime(2025, 11, 2, 23, 0),
        eval_start=datetime(2025, 11, 3, 0, 0),
        eval_end=datetime(2025, 11, 9, 23, 0),
        note="Follows DST fall-back (Sun 2025-11-02 01:00)",
    ),
    Fold(
        fold_id="fold_4",
        train_start=datetime(2025, 2, 5, 0, 0),
        origin=datetime(2025, 11, 30, 23, 0),
        eval_start=datetime(2025, 12, 1, 0, 0),
        eval_end=datetime(2025, 12, 7, 23, 0),
        note="Post-Thanksgiving week (Thu Dec 4 lag_168h hits Nov 27)",
    ),
)

FINAL_HOLDOUT = Fold(
    fold_id="holdout",
    train_start=datetime(2025, 2, 5, 0, 0),
    origin=datetime(2025, 12, 14, 23, 0),
    eval_start=datetime(2025, 12, 15, 0, 0),
    eval_end=datetime(2025, 12, 21, 23, 0),
    note="Locked final test week; never used for tuning",
)


def hour_band_sql(hour_col: str = "hour") -> str:
    """Return SQL CASE expression grouping hour (0-23) into operational hour bands."""
    return (
        "CASE "
        f"WHEN {hour_col} BETWEEN 0 AND 5 THEN 'night' "
        f"WHEN {hour_col} BETWEEN 6 AND 9 THEN 'am_peak' "
        f"WHEN {hour_col} BETWEEN 10 AND 15 THEN 'midday' "
        f"WHEN {hour_col} BETWEEN 16 AND 19 THEN 'pm_peak' "
        "ELSE 'evening' END"
    )


def assign_zone_tiers(
    con: duckdb.DuckDBPyConnection,
    source_table: str,
    cutoff_time: datetime,
    target_table: str = "_zone_tiers",
) -> str:
    """Assign volume tiers strictly from observations at ``pickup_hour <= cutoff_time``."""
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {target_table} AS
        WITH span AS (
            SELECT greatest(1, count(DISTINCT pickup_hour))::DOUBLE AS n_hours
            FROM {source_table}
            WHERE pickup_hour <= CAST(? AS TIMESTAMP)
        ),
        totals AS (
            SELECT
                zone_id,
                sum(trips)::DOUBLE AS trips_train
            FROM {source_table}
            WHERE pickup_hour <= CAST(? AS TIMESTAMP)
            GROUP BY zone_id
        )
        SELECT
            t.zone_id,
            t.trips_train * ({HOURS_PER_YEAR} / s.n_hours) AS annualized_trips,
            CASE
                WHEN t.trips_train * ({HOURS_PER_YEAR} / s.n_hours) >= 500000 THEN 'high'
                WHEN t.trips_train * ({HOURS_PER_YEAR} / s.n_hours) >= 50000 THEN 'medium'
                WHEN t.trips_train * ({HOURS_PER_YEAR} / s.n_hours) >= 1000 THEN 'low'
                ELSE 'sparse'
            END AS zone_tier
        FROM totals t
        CROSS JOIN span s
        """,
        [cutoff_time, cutoff_time],
    )
    return target_table
