import duckdb
import pandas as pd
import pytest

from fleetsense.districts import (
    DISTRICT_MAP_PATH,
    load_district_mapping,
    materialize_district_tables,
    rollup_zone_forecasts_to_districts,
)


def test_district_mapping_covers_all_265_zones_cleanly():
    df = load_district_mapping(DISTRICT_MAP_PATH)
    assert len(df) == 265
    assert df["zone_id"].nunique() == 265
    assert df["district_id"].nunique() == 11
    assert not df[["zone_id", "district_id", "district_name", "district_group"]].isna().any().any()
    assert set(df.loc[df["zone_id"].isin([1, 132, 138]), "district_id"]) == {"airports"}
    assert set(df.loc[df["zone_id"].isin([264, 265]), "district_id"]) == {"special_unassigned"}


def test_rollup_zone_forecasts_conserves_exact_totals():
    mapping = pd.DataFrame(
        {
            "zone_id": [1, 2, 3],
            "borough": ["Manhattan", "Manhattan", "Brooklyn"],
            "zone": ["A", "B", "C"],
            "service_zone": ["Yellow Zone", "Yellow Zone", "Boro Zone"],
            "district_id": ["manhattan_midtown", "manhattan_midtown", "brooklyn"],
            "district_name": ["Midtown Manhattan", "Midtown Manhattan", "Brooklyn"],
            "district_group": ["Manhattan", "Manhattan", "Brooklyn"],
        }
    )
    zone_df = pd.DataFrame(
        {
            "zone_id": [1, 2, 3, 1, 2, 3],
            "pickup_hour": [
                pd.Timestamp("2025-12-01 00:00"),
                pd.Timestamp("2025-12-01 00:00"),
                pd.Timestamp("2025-12-01 00:00"),
                pd.Timestamp("2025-12-01 01:00"),
                pd.Timestamp("2025-12-01 01:00"),
                pd.Timestamp("2025-12-01 01:00"),
            ],
            "predicted_trips": [10.5, 20.25, 5.0, 11.0, 19.0, 4.5],
            "baseline_trips": [12.0, 18.0, 6.0, 10.0, 20.0, 5.0],
        }
    )
    rolled = rollup_zone_forecasts_to_districts(zone_df, mapping)
    assert len(rolled) == 4
    assert rolled["predicted_trips"].sum() == pytest.approx(zone_df["predicted_trips"].sum())
    assert rolled["baseline_trips"].sum() == pytest.approx(zone_df["baseline_trips"].sum())
    mt_0 = rolled[
        (rolled["district_id"] == "manhattan_midtown")
        & (rolled["pickup_hour"] == pd.Timestamp("2025-12-01 00:00"))
    ].iloc[0]
    assert mt_0["predicted_trips"] == pytest.approx(30.75)
    assert mt_0["n_zones"] == 2


def test_rollup_rejects_unmapped_zone():
    mapping = pd.DataFrame(
        {
            "zone_id": [1],
            "district_id": ["manhattan_midtown"],
            "district_name": ["Midtown Manhattan"],
            "district_group": ["Manhattan"],
        }
    )
    zone_df = pd.DataFrame(
        {
            "zone_id": [1, 999],
            "pickup_hour": [pd.Timestamp("2025-12-01 00:00")] * 2,
            "predicted_trips": [10.0, 5.0],
            "baseline_trips": [10.0, 5.0],
        }
    )
    with pytest.raises(ValueError, match="Unmapped zone_id"):
        rollup_zone_forecasts_to_districts(zone_df, mapping)


def test_materialize_district_tables_in_duckdb(tmp_path):
    db = tmp_path / "test.duckdb"
    con = duckdb.connect(str(db))
    con.execute(
        "CREATE TABLE dim_zones (zone_id INTEGER, borough VARCHAR, zone VARCHAR, service_zone VARCHAR)"
    )
    con.executemany(
        "INSERT INTO dim_zones VALUES (?, ?, ?, ?)",
        [(10, "Manhattan", "Z1", "Yellow Zone"), (20, "Brooklyn", "Z2", "Boro Zone")],
    )
    con.close()

    map_csv = tmp_path / "map.csv"
    pd.DataFrame(
        {
            "zone_id": [10, 20],
            "borough": ["Manhattan", "Brooklyn"],
            "zone": ["Z1", "Z2"],
            "service_zone": ["Yellow Zone", "Boro Zone"],
            "district_id": ["d1", "d2"],
            "district_name": ["District 1", "District 2"],
            "district_group": ["G1", "G2"],
        }
    ).to_csv(map_csv, index=False)

    stats = materialize_district_tables(db, map_csv)
    assert stats == {"n_zones": 2, "n_districts": 2}
    rcon = duckdb.connect(str(db), read_only=True)
    assert rcon.execute("SELECT count(*) FROM zone_district_map").fetchone()[0] == 2
    assert rcon.execute("SELECT count(*) FROM dim_districts").fetchone()[0] == 2
    rcon.close()
