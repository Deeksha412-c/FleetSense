import pandas as pd

from fleetsense.evaluate import compute_evaluation_tables, write_evaluation_report


def test_compute_evaluation_tables_names_losing_segments(tmp_path):
    mapping = pd.DataFrame(
        {
            "zone_id": [1, 2],
            "district_id": ["manhattan_midtown", "queens"],
            "district_name": ["Midtown Manhattan", "Queens"],
            "district_group": ["Manhattan", "Queens"],
        }
    )
    preds = pd.DataFrame(
        {
            "fold_id": ["fold_1", "fold_1", "fold_1", "fold_1"],
            "zone_id": [1, 1, 2, 2],
            "pickup_hour": [
                pd.Timestamp("2025-09-01 08:00"),
                pd.Timestamp("2025-09-01 22:00"),
                pd.Timestamp("2025-09-01 08:00"),
                pd.Timestamp("2025-09-01 22:00"),
            ],
            "zone_tier": ["high", "high", "sparse", "sparse"],
            "hour_band": ["am_peak", "evening", "am_peak", "evening"],
            "actual_trips": [100.0, 50.0, 2.0, 1.0],
            "baseline_pred": [110.0, 52.0, 2.0, 1.0],  # SN errors: 10, 2, 0, 0
            "pred_lgbm_l1": [102.0, 58.0, 5.0, 1.0],   # beats am_peak/high; loses evening/sparse/queens
        }
    )
    overview, by_hour, losing = compute_evaluation_tables(preds, mapping)
    assert not overview.empty
    assert not by_hour.empty

    losing_pairs = set(zip(losing["level"], losing["segment"], strict=True))
    assert ("zone_tier", "sparse") in losing_pairs
    assert ("hour_band", "evening") in losing_pairs
    assert ("hour_of_day", "22:00") in losing_pairs
    assert ("district", "queens") in losing_pairs
    assert ("hour_band", "am_peak") not in losing_pairs

    md_path = write_evaluation_report(overview, by_hour, losing, tmp_path / "evaluation.md")
    text = md_path.read_text(encoding="utf-8")
    assert "## Evaluation" in text
    assert "sparse" in text
    assert "evening" in text
    assert "22:00" in text
    assert "queens" in text
