"""End-to-end runnable MP036 analysis, training, registry, monitoring and prediction."""
from __future__ import annotations

from pathlib import Path
import json
import yaml
import joblib
import mlflow
import pandas as pd
from mlflow import sklearn as mlflow_sklearn
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from .data import FEATURES, TARGET, clean_data, inspect_data, sha256_file
from .modeling import make_model
from .monitoring import grouped_mae, population_stability_index

ROOT = Path(__file__).resolve().parents[2]


def run() -> dict:
    config = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    p = config["paths"]
    train_raw = pd.read_csv(ROOT / p["train"])
    later_raw = pd.read_csv(ROOT / p["later"])
    holdout_raw = pd.read_csv(ROOT / p["holdout"])
    # checks expect paths relative to project root for the reproducibility hash
    import os
    old = os.getcwd()
    os.chdir(ROOT)
    try:
        issues = inspect_data(train_raw, later_raw, holdout_raw)
    finally:
        os.chdir(old)
    train = clean_data(train_raw, issues)
    later = clean_data(later_raw, issues)
    # Sensor outages become missing values; the pipeline imputes from training values.
    outage = issues["stuck_sensor"]
    if outage["present"]:
        dates = pd.to_datetime(train["date"], errors="coerce")
        mask = dates.between(pd.Timestamp(outage["start_date"]), pd.Timestamp(outage["end_date"]))
        train.loc[mask, outage["column"]] = float("nan")
        later_dates = pd.to_datetime(later["date"], errors="coerce")
        later_mask = later_dates.between(pd.Timestamp(outage["start_date"]), pd.Timestamp(outage["end_date"]))
        later.loc[later_mask, outage["column"]] = float("nan")
    # Drop administrative fields and all post-outcome information from features.
    X = train[FEATURES]
    y = train[TARGET]
    X_later, y_later = later[FEATURES], later[TARGET]
    Xtr, Xval, ytr, yval = train_test_split(X, y, test_size=config["model"]["validation_fraction"], random_state=config["model"]["random_state"])

    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("MP036_Tiffin_Delivery")
    sha = issues["data_sha256"]
    candidates = [
        {"kind": "random_forest", "n_estimators": 300, "max_depth": None, "min_samples_leaf": 2},
        {"kind": "extra_trees", "n_estimators": 300, "max_depth": None, "min_samples_leaf": 2},
        {"kind": "gradient_boosting", "n_estimators": 200, "max_depth": 3, "min_samples_leaf": 2},
    ]
    scores = []
    for params in candidates:
        model = make_model(**params, random_state=42)
        model.fit(Xtr, ytr)
        mae = float(mean_absolute_error(yval, model.predict(Xval)))
        with mlflow.start_run(run_name=f"v1_{params['kind']}") as active:
            mlflow.log_params({**params, "data_sha256": sha, "target": TARGET})
            mlflow.log_metric("mae_validation", mae)
            mlflow_sklearn.log_model(model, artifact_path="model", serialization_format="cloudpickle")
            scores.append((mae, params, active.info.run_id))
    best_mae, best_params, best_run_id = min(scores, key=lambda x: x[0])
    v1 = make_model(**best_params, random_state=42)
    v1.fit(X, y)
    # Ensure registry version 1 represents the final v1 trained on cleaned train only.
    with mlflow.start_run(run_name="v1_final_train_only") as active:
        mlflow.log_params({**best_params, "data_sha256": sha, "model_stage": "v1_full_train"})
        mlflow.log_metric("mae_validation", best_mae)
        logged = mlflow_sklearn.log_model(v1, artifact_path="model", registered_model_name="MP036_Tiffin_Delivery_Model", serialization_format="cloudpickle")
        best_run_id = active.info.run_id
    client = MlflowClient()
    # Read registered version id from model URI or find the most recent model version.
    versions = client.search_model_versions("name='MP036_Tiffin_Delivery_Model'")
    v1_version = max(int(v.version) for v in versions)
    pred_later = v1.predict(X_later)
    mae_groups = grouped_mae(later, pred_later)
    ordered_later = later.sort_values("date", kind="stable").reset_index(drop=True)
    cut = int(len(ordered_later) * .70)
    adapt, check = ordered_later.iloc[:cut], ordered_later.iloc[cut:]
    v2 = make_model(**best_params, random_state=42)
    v2.fit(pd.concat([train[FEATURES], adapt[FEATURES]], ignore_index=True), pd.concat([train[TARGET], adapt[TARGET]], ignore_index=True))
    mae_v1_check = float(mean_absolute_error(check[TARGET], v1.predict(check[FEATURES])))
    mae_v2_check = float(mean_absolute_error(check[TARGET], v2.predict(check[FEATURES])))
    decision = "promote" if mae_v2_check <= mae_v1_check * (1 - config["monitoring"]["promotion_relative_mae_reduction"]) else "keep"
    with mlflow.start_run(run_name="v2_retrained") as active:
        mlflow.log_params({"data_sha256": sha, "train_rows": len(train) + len(adapt), "later_adaptation_rows": len(adapt), "split": "first_70_percent_by_date"})
        mlflow.log_metric("mae_check", mae_v2_check)
        mlflow_sklearn.log_model(v2, artifact_path="model", registered_model_name="MP036_Tiffin_Delivery_Model", serialization_format="cloudpickle")
        v2_run_id = active.info.run_id
    versions = client.search_model_versions("name='MP036_Tiffin_Delivery_Model'")
    v2_version = max(int(v.version) for v in versions)
    chosen = v2 if decision == "promote" else v1
    chosen_version = v2_version if decision == "promote" else v1_version
    client.set_registered_model_alias("MP036_Tiffin_Delivery_Model", "champion", str(chosen_version))
    model_path = ROOT / p["model"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(chosen, model_path)
    psi = {col: population_stability_index(train[col], later[col], bins=config["monitoring"]["psi_bins"]) for col in ["distance_km", "tiffins", "handovers", "wait_at_station_min", "rider_age", "temp_c"]}
    holdout_predictions = chosen.predict(holdout_raw[FEATURES])
    out = pd.DataFrame({"record_id": holdout_raw["record_id"], "prediction": holdout_predictions})
    pred_path = ROOT / p["predictions"]
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(pred_path, index=False)
    # Fill the assignment form while retaining every requested key.
    findings = yaml.safe_load((ROOT / p["findings"]).read_text(encoding="utf-8"))
    findings["data_issues"] = {k: {key: val for key, val in v.items() if key in findings["data_issues"][k]} for k, v in issues.items() if k in findings["data_issues"]}
    findings["tracking"] = {"experiment_name": "MP036_Tiffin_Delivery", "best_run_id": best_run_id, "registered_model_name": "MP036_Tiffin_Delivery_Model", "champion_version": int(chosen_version)}
    findings["monitoring"] = {"psi": psi, "most_drifted_feature": max(psi, key=psi.get), "mae_by_group": mae_groups, "worst_served_group": max(mae_groups, key=mae_groups.get), "mae_v1_on_check": mae_v1_check, "mae_v2_on_check": mae_v2_check, "decision": decision}
    (ROOT / p["findings"]).write_text(yaml.safe_dump(findings, sort_keys=False, allow_unicode=True), encoding="utf-8")
    results = {"issues": issues, "validation_runs": [{"params": q, "mae": m, "run_id": rid} for m, q, rid in scores], "mae_by_group": mae_groups, "psi": psi, "mae_v1_on_check": mae_v1_check, "mae_v2_on_check": mae_v2_check, "decision": decision, "champion_version": int(chosen_version), "holdout_rows": len(out), "v2_run_id": v2_run_id}
    (ROOT / "reports" / "run_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
