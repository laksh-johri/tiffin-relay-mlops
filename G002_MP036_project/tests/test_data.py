import pandas as pd
from src.mp036.data import clean_data


def test_cleaning_removes_leakage_and_duplicates():
    frame = pd.DataFrame({"record_id": ["a", "a"], "route_zone": ["Central", "Central"], "transport": ["bicycle", "bicycle"], "distance_km": [1, 1], "tiffins": [5, 5], "handovers": [0, 0], "wait_at_station_min": [2, 2], "rider_age": [30, 30], "temp_c": [25, 25], "delivered_min_from_receipt": [12, 12], "delivery_min": [12, 12]})
    issues = {"sentinel_value": {"present": False}, "unit_mixup": {"present": False}, "target_typos": {"values": []}}
    cleaned = clean_data(frame, issues)
    assert len(cleaned) == 1
    assert "delivered_min_from_receipt" not in cleaned.columns
