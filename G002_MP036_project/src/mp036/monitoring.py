"""Distribution shift and subgroup metrics."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


def population_stability_index(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """PSI using reference quantile cut points and a small count smoothing term."""
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, bins=edges)[0].astype(float)
    c = np.histogram(cur, bins=edges)[0].astype(float)
    rp = (r + .5) / (r.sum() + .5 * len(r))
    cp = (c + .5) / (c.sum() + .5 * len(c))
    return float(np.sum((cp - rp) * np.log(cp / rp)))


def grouped_mae(frame: pd.DataFrame, predictions: np.ndarray) -> dict[str, float]:
    scored = frame[["route_zone", "delivery_min"]].copy()
    scored["prediction"] = predictions
    return {str(group): float(mean_absolute_error(g.delivery_min, g.prediction)) for group, g in scored.groupby("route_zone")}
