# Constrained Time-Series Risk Modeling (NASA N-CMAPSS / CMAPSS-style)

A clean, modular Python pipeline for **large-scale time-series risk modeling under operational constraints**.
It predicts Remaining Useful Life (RUL) from multivariate sensor streams, then performs **constraint-aware optimization**
to decide which assets to flag when resources (e.g., inspection/maintenance budget) are limited.

This framing mirrors real-time risk scoring systems where you must balance detection performance with **strict capacity constraints**.

## What’s in the repo

- **Sequence model:** LSTM regressor (PyTorch)
- **Tabular baseline:** XGBoost regressor (engineered features)
- **Optimization layer:** budget-constrained flagging + threshold search
- **Engineering rigor:** config-driven runs, reproducible splits, metrics + plots emitted to `results/`

> Note: This repo ships with a tiny synthetic CMAPSS-style sample CSV for a fast demo.
> Swap in NASA N-CMAPSS / CMAPSS data by dropping a CSV with the same column schema.

## Repository structure

```
cmaps_optimization_pipeline/
├── README.md
├── requirements.txt
├── config.yaml
├── data/
│   └── sample_cmaps_subset.csv
├── src/
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── model_lstm.py
│   ├── model_xgboost.py
│   ├── train.py
│   ├── evaluate.py
│   └── threshold_optimization.py
└── results/
    ├── metrics.json
    └── plots/
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train --config config.yaml --model xgboost
python -m src.train --config config.yaml --model lstm
python -m src.threshold_optimization --config config.yaml
```

Outputs:
- `results/metrics.json` (per-model RMSE + classification metrics under constraints)
- `results/plots/*` (calibration + PR + lift-style plots)

## Constraint-based optimization (core idea)

1) Predict RUL (regression).  
2) Convert to risk: `high_risk = (RUL < threshold)`  
3) Under a **budget constraint** (flag only top *X%* most risky), evaluate precision/recall and missed failures.

This is implemented in `src/threshold_optimization.py` and is designed to generalize to any “rank + allocate under constraints” setting.

## Production-minded notes

- **Batch processing:** avoids per-row Python loops where possible
- **Separation:** training vs inference artifacts
- **Reproducibility:** config + fixed seeds + unit-based split
- **Scalability:** pattern supports sharded ingestion and windowed batching

## Swap in real NASA data

If you use NASA N-CMAPSS / CMAPSS, export to a CSV that includes:
- `unit` (engine id), `time` (cycle), sensors `s1..sN`, and target `rul`

Then set `data.path` + `sensor_cols` in `config.yaml`.

---

### Suggested “send to recruiter” note

> I’m sharing a modular time-series risk modeling framework built on CMAPSS-style sensor data.  
> It demonstrates: (1) LSTM vs XGBoost benchmarking, (2) constraint-based risk optimization under a budget,  
> (3) scalable preprocessing, and (4) reproducible, production-style pipeline structure.


## Interpretability & governance

Run SHAP for the XGBoost model:

```bash
python -m src.interpretability_shap --config config.yaml
```

Governance templates:
- `docs/GOVERNANCE.md`
- `docs/MODEL_CARD.md`
- `docs/DATA_CARD.md`
