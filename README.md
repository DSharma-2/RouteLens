# RouteLens — AI-Powered Delivery Intelligence

> Predict delivery delays before they happen, explain why, and prescribe low-cost interventions.

This repository contains a modular end-to-end prototype for delivery delay prediction, explainability and prescriptive recommendations with production-ready monitoring. The application front-end is a Streamlit app (`app.py`) that ties together data ingestion, feature engineering, model training, explainability (SHAP), prescription heuristics/optimization, and drift monitoring.

## Quick facts
- Language: Python 3
- UI: Streamlit (`app.py`)
- Key ML: XGBoost / LightGBM, optional stacking & pseudo-labeling
- Explainability: SHAP
- Monitoring: PSI / ECE-based drift detection
- Prescription: Heuristic + optional OR-Tools optimization

## Repo layout

```
RouteLens/
├─ app.py                      # Streamlit application (entrypoint)
├─ requirements.txt            # Python dependencies
├─ data/                       # CSV datasets used by the app
│  ├─ orders.csv
│  ├─ delivery_performance.csv
│  ├─ routes_distance.csv
│  ├─ cost_breakdown.csv
│  ├─ customer_feedback.csv
│  ├─ vehicle_fleet.csv
│  └─ warehouse_inventory.csv
└─ modules/                    # Modular pipeline components
   ├─ data.py                  # Data loader, pandera contracts, quality checks
   ├─ features.py              # Feature engineering & MMT builder
   ├─ model.py                 # Model training, ensemble, calibration, conformal wrapper
   ├─ explain.py               # SHAP explainability wrapper & reason-code helpers
   ├─ prescribe.py             # Prescription engine & policy simulation
   └─ monitor.py               # Drift & production monitoring utilities
```

## Data overview

- `orders.csv`: order-level metadata (Order_ID, Order_Date, Customer_Segment, Priority, Product_Category, Order_Value_INR, Origin, Destination, Special_Handling, ...)
- `delivery_performance.csv`: actual vs promised delivery days, carrier info, status, customer rating, delivery cost
- `routes_distance.csv`: route distances, fuel consumption, tolls, traffic delay minutes, weather impact
- `cost_breakdown.csv`: per-order cost decomposition (fuel, labor, maintenance, penalties, etc.)
- `customer_feedback.csv`: ratings and textual feedback
- `vehicle_fleet.csv`: vehicle attributes (type, capacity, fuel efficiency, CO₂, status)
- `warehouse_inventory.csv`: stock and storage data by warehouse

The app expects a `data/` folder adjacent to `app.py` by default. You can point the Streamlit sidebar to a different directory if required.

## Requirements & installation

There is a curated `requirements.txt` in the repo. To set up a virtual environment and install dependencies (macOS / zsh):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Important packages used by the project (also in `requirements.txt`):
- pandas, numpy, scikit-learn
- xgboost, lightgbm
- shap
- streamlit, plotly
- imbalanced-learn, scipy, pandera (data contracts)
- ortools (optional — for optimization in prescriptions)

Note: SHAP explanations and model training can be memory/CPU intensive. For large datasets prefer machine with sufficient RAM and (optionally) GPU support for XGBoost/LightGBM.

## Run the app

After installing dependencies, run the Streamlit UI:

```bash
streamlit run app.py
```

Open the UI in your browser (Streamlit will provide the URL). Use the sidebar to configure data directory, business penalties (C_FN / C_FP), threshold mode (optimal/manual), and toggles for conformal gating and advanced ML options (ensemble, pseudo-labeling, feature interactions).

## What each module does

- `modules/data.py`: robust CSV loading, pandera schemas, and data quality checks.
- `modules/features.py`: builds the Master Modelling Table (MMT), target creation (is_delayed), and engineered features (LPI, CRI, RRI, VQI, rolling features, cost metrics).
- `modules/model.py`: DelayPredictor and helpers — train XGBoost/LightGBM models, stacking ensemble, calibration, ConformalWrapper for confidence gating, pseudo-labeling, adversarial validation, scoring and cost-curve computations.
- `modules/explain.py`: SHAP wrapper for global and per-order explanations and fallbacks for reason-code generation.
- `modules/prescribe.py`: PrescriptionEngine — recommends carrier swaps, route tweaks, vehicle reassignments, computes expected action costs and penalties avoided, and can simulate ROI/CO₂ impact. Optional OR-Tools integration if installed.
- `modules/monitor.py`: DriftMonitor and ProductionMonitor that compute PSI for features, chi-square target drift, ECE calibration drift, and export monitoring reports.

## Key features exposed in the Streamlit app

- Executive Dashboard: KPIs, decision curve, top-k capture, cohort heatmaps, and threshold recommendations.
- Delay Predictor: train models with advanced options (ensemble, pseudo-labeling, feature interactions) and preview per-order risk with confidence intervals.
- Model Performance: ROC/PR/Lift curves, calibration plots, cost curve and optimal threshold (θ*).
- Prescriptions: actionable recommendations per-order and policy simulation (financial and CO₂ impact).
- Explainability: SHAP-based global and per-order explanations with humanized reason codes.
- ROI & Impact: policy backtests, bootstrapped uncertainty, and projected annual impact.
- Data Quality & Monitoring: completeness, leakage checks, PSI heatmaps, alert triage, and drift reports.

## Developer notes / where to change behavior

- Business costs: configure `C_FN` and `C_FP` in the Streamlit sidebar to change trade-offs used by cost-curve and threshold selection.
- Advanced ML options: toggle ensemble, pseudo-labeling and feature interactions in the UI or in `train_model` call in `app.py`.
- Data contracts: update `modules/data.py` pandera schemas if your CSV formats change.
- Prescription optimization: OR-Tools is optional — install `ortools` to enable LP-based route/vehicle optimization.

## Testing

There is `pytest` in `requirements.txt`; recommended to add unit tests under a `tests/` folder using `pytest` for core modules (data contracts, features, model training helpers). Running unit tests:

```bash
pytest -q
```

## Troubleshooting

- If Streamlit fails to start, check that the virtualenv is activated and `streamlit` is installed.
- SHAP computations can fail on odd dtypes — ensure feature columns are numeric and properly encoded before requesting SHAP explanations.
- If training is slow, sample data or enable GPU support for XGBoost/LightGBM.

## Next steps / suggestions

- Add automated unit tests and CI to validate data contracts and model training.
- Add a lightweight Dockerfile for reproducible deploys.
- Persist model artifacts (joblib) and expose a minimal inference API for real-time scoring.

---

Files read while authoring this README: all CSVs in `data/`, all Python files under `modules/`, and `app.py` (full app). If you'd like, I can:

- run a test training locally (if you want me to run commands here),
- add example unit tests for `modules/features.py` and `modules/model.py`, or
- generate a minimal Dockerfile and Procfile for deployment.

If you want any of those, tell me which and I will proceed.

---
© RouteLens
