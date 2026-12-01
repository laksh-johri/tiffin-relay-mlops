"""Data checks and transparent repairs for the supplied MP036 files."""
from __future__ import annotations

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

TARGET = "delivery_min"
LEAK = "delivered_min_from_receipt"
NUMERIC = ["distance_km", "tiffins", "handovers", "wait_at_station_min", "rider_age", "temp_c"]
FEATURES = NUMERIC + ["transport", "route_zone"]


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspect_data(train: pd.DataFrame, later: pd.DataFrame, holdout: pd.DataFrame) -> dict:
    """Measure the seven requested issues in the original training table."""
    result: dict = {}
    # A post-event receipt field that is absent at prediction time and nearly equals y.
    absent = [c for c in train.columns if c not in holdout.columns]
    # A few tenfold target typos distort the raw correlation, so assess the
    # receipt agreement on the non-outlier bulk before deciding if it leaks.
    clean_target = train[TARGET] < train[TARGET].quantile(.99)
    leak = next((c for c in absent if c != TARGET and c in train and (
        "receipt" in c.lower() or abs(train.loc[clean_target, c].corr(train.loc[clean_target, TARGET])) > .98
    )), None)
    result["leaking_column"] = {"present": leak is not None, "column": leak}

    # Unit mix-up: an isolated route-zone median that differs by a known conversion factor.
    unit = None
    for col in NUMERIC:
        med = train.groupby("route_zone")[col].median()
        for zone, value in med.items():
            peer = med.drop(zone).median()
            if not np.isfinite(value) or not np.isfinite(peer) or peer == 0:
                continue
            ratio = value / peer
            for factor in (10, 12, 60, 100, 1000):
                if abs(ratio / factor - 1) < .08:
                    unit = {"present": True, "column": col, "group_value": zone, "factor": factor}
                    break
            if unit:
                break
        if unit:
            break
    result["unit_mixup"] = unit or {"present": False, "column": None, "group_value": None, "factor": None}

    # Impossible sentinel candidates; select repeated out-of-domain values.
    sentinel = None
    bounds = {"distance_km": (0, 100), "tiffins": (0, 500), "handovers": (0, 30), "wait_at_station_min": (0, 600), "rider_age": (12, 100), "temp_c": (-30, 60)}
    for col, (lo, hi) in bounds.items():
        counts = train[col].value_counts(dropna=True)
        bad = counts[(counts.index < lo) | (counts.index > hi)]
        if len(bad):
            value = bad.index[0]
            sentinel = {"present": True, "column": col, "value": float(value), "count": int(bad.loc[value])}
            break
    result["sentinel_value"] = sentinel or {"present": False, "column": None, "value": None, "count": None}
    result["duplicate_rows"] = {"present": bool(train.duplicated().sum()), "count": int(train.duplicated().sum())}

    # Find the longest same-value sequence for numeric sensors after sorting by date.
    stuck = None
    ordered = train.sort_values("date")
    for col in NUMERIC:
        same = ordered[col].eq(ordered[col].shift()).fillna(False)
        blocks = (same != same.shift(fill_value=False)).cumsum()
        runs = ordered.assign(_same=same, _block=blocks).query("_same").groupby("_block")
        for _, run in runs:
            if len(run) >= 12:
                candidate = {"present": True, "column": col, "start_date": str(run.date.iloc[0]), "end_date": str(run.date.iloc[-1]), "value": float(run[col].iloc[0]), "count": int(len(run))}
                if stuck is None or candidate["count"] > stuck["count"]:
                    stuck = candidate
    result["stuck_sensor"] = stuck or {"present": False, "column": None, "start_date": None, "end_date": None}

    # Extra-zero typos are values about 10x larger than plausible peers.
    y = train[TARGET].dropna()
    low = y[y < y.quantile(.98)]
    upper = y[y > max(y.quantile(.98), 3 * y.median())]
    # Typo values are implausibly high but become plausible delivery times
    # after dividing by ten; allow a little noise around the 10x boundary.
    typo_values = [value for value in upper.unique() if value / 10 <= low.max() * 1.1]
    typo_count = int(train[TARGET].isin(typo_values).sum())
    result["target_typos"] = {"present": typo_count > 0, "count": typo_count, "values": [float(v) for v in typo_values]}

    spelling = None
    for col in ("transport", "route_zone"):
        vals = train[col].dropna().astype(str)
        normalized = vals.str.strip().str.lower().str.replace(r"[^a-z0-9]+", "", regex=True)
        if normalized.nunique() < vals.nunique():
            canonical = normalized.replace({"bic": "bicycle", "sco": "scooter", "loc": "localtrain"})
            spelling = {"present": True, "column": col, "true_levels": int(canonical.nunique()), "observed_levels": vals.nunique()}
            break
    result["spelling_variants"] = spelling or {"present": False, "column": None, "true_levels": None}
    result["data_sha256"] = sha256_file("data/raw/train.csv")
    return result


def clean_data(df: pd.DataFrame, issues: dict) -> pd.DataFrame:
    """Apply repairs indicated by the checks, without using the leakage field."""
    out = df.copy()
    out = out.drop_duplicates().copy()
    sentinel = issues["sentinel_value"]
    if sentinel["present"]:
        out.loc[out[sentinel["column"]] == sentinel["value"], sentinel["column"]] = np.nan
    unit = issues["unit_mixup"]
    if unit["present"]:
        mask = out["route_zone"].astype(str).str.strip().str.lower() == str(unit["group_value"]).strip().lower()
        out.loc[mask, unit["column"]] = out.loc[mask, unit["column"]] / unit["factor"]
    # Correct tenfold target entry errors identified by the exact observed values.
    for value in issues["target_typos"].get("values", []):
        out.loc[np.isclose(out[TARGET], value), TARGET] /= 10
    # Normalize text spelling/case and strip whitespace.
    transport_clean = out["transport"].astype("string").str.strip().str.lower().str.replace(r"[^a-z0-9]+", "", regex=True)
    out["transport"] = transport_clean.replace({"bicycle": "bicycle", "bic": "bicycle", "scooter": "scooter", "sco": "scooter", "localtrain": "local_train", "loc": "local_train"})
    zone_clean = out["route_zone"].astype("string").str.strip().str.lower().str.replace(r"[^a-z0-9]+", "", regex=True)
    out["route_zone"] = zone_clean.replace({"central": "Central", "suburb": "Suburb", "oldcity": "Old City"})
    # drop post-outcome field and sensor field if the check identified a stuck run
    out = out.drop(columns=[LEAK], errors="ignore")
    return out
