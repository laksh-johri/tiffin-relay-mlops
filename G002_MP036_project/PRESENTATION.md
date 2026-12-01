# 5-minute presentation walkthrough

## 1. Problem (30 sec)
We predict elapsed delivery time, `delivery_min`, as a regression task. We report mean absolute error in minutes because it is directly interpretable as the typical time miss.

## 2. Data checks and leakage (60 sec)
Run `python -m src.mp036.pipeline`; `src/mp036/data.py` measures the seven requested data issues on the original files and records the source SHA-256. We remove duplicate rows, repair the detected unit/sentinel/target/spelling problems, and exclude the receipt-derived post-event column from model features. The raw file remains unchanged.

## 3. Training and tracking (60 sec)
The pipeline compares three scikit-learn regressors on a fixed validation split, logs their parameters, source hash, and MAE in local MLflow SQLite tracking, then registers a v1 model. Numeric missing values are median-imputed; categorical values are mode-imputed and one-hot encoded. The same deterministic preprocessing is inside the model pipeline.

## 4. API and deployment (60 sec)
`POST /predict` accepts the eight business inputs; Pydantic rejects distance above 35 km and fewer than 2.5 tiffins with HTTP 422. `GET /health` returns `{"status":"ok"}`. JSON prediction logs avoid recording request details. Docker and Kubernetes manifests specify image `mp036-api:1.0`, four replicas, port mapping 80→8000, and health probes.

## 5. Monitoring and promotion (60 sec)
We calculate 10-bin PSI for the six numeric input columns and v1 MAE per route zone. We sort the July–August rows by date, train v2 using the first 70% alongside cleaned training data, and compare both versions on the final 30%. The code promotes only when v2 MAE is at least 8% lower. The selected champion produces one prediction for each September record.

## Demo commands

```powershell
python -m src.mp036.pipeline
pytest -q
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then show `/docs`, `reports/findings.yaml`, the MLflow run table, and `predictions/holdout_predictions.csv`. The project files include the results measured on the supplied dataset; rerunning creates new MLflow run ids.

## Measured results from the supplied files

- Data checks found the post-event `delivered_min_from_receipt` leakage column, 60 duplicate extra rows, a stuck `wait_at_station_min` sensor from 2026-04-25 through 2026-05-14, eight targets typed 10x too high, and transport spelling variants with three true categories. The checks found no unit mix-up or sentinel value.
- Best validation setting was Gradient Boosting (200 estimators, depth 3), with validation MAE **3.08 minutes**. The validation run id is `11853bea13724e32857fea486a8cdea7`.
- Largest PSI shift was `distance_km` (**2.99**). v1 performed worst for `Suburb` on the later set (MAE **27.75 minutes**).
- On the final 30% of later data, v1 MAE was **16.44 minutes** and v2 MAE was **4.99 minutes** (about **69.7% lower**). The project therefore promotes v2; champion registry version is **2**.
- The holdout file has 250 rows and the generated CSV contains exactly `record_id,prediction`.

These numbers are from this local run; rerunning creates new MLflow run ids.
