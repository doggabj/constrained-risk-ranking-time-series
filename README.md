
# Constrained Risk Ranking for Time-Series Systems
### Budget-Constrained Risk Scoring with Explainability & Governance

A modular, production-oriented machine learning framework for **risk scoring under operational constraints**, demonstrated using a CMAPSS-style time-series dataset.

This repository reflects how real-world fraud and risk systems operate:

- Continuous risk scoring
- Capacity-constrained decision allocation
- Architecture benchmarking (sequence vs tabular)
- Explainability-first design
- Governance-ready artifacts

---

# Problem Framing

Most ML systems optimize RMSE or AUC.

Real-world risk systems must answer:

> If we can only investigate 10% of cases, which ones should we flag?

This project implements:

1. Continuous risk modeling (RUL regression → risk proxy)
2. Conversion to binary risk labels
3. Budget-constrained ranking (top X%)
4. Threshold optimization under false negative constraints
5. SHAP-based interpretability
6. Governance artifacts for auditability

Although demonstrated on a CMAPSS-style degradation dataset, the methodology directly generalizes to:

- Fraud detection
- Transaction monitoring
- Credit risk triage
- Operational risk prioritization

---

# Repository Structure

```
constrained-risk-ranking-time-series/
│
├── README.md
├── requirements.txt
├── config.yaml
│
├── data/
│   └── sample_cmaps_subset.csv
│
├── src/
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── model_xgboost.py
│   ├── model_lstm.py
│   ├── train.py
│   ├── evaluate.py
│   ├── threshold_optimization.py
│   └── interpretability_shap.py
│
├── docs/
│   ├── GOVERNANCE.md
│   ├── MODEL_CARD.md
│   └── DATA_CARD.md
│
└── results/
    ├── metrics.json
    ├── shap_top_features_xgboost.json
    ├── governance_explainability_metrics.json
    └── plots/
```

---

# Quickstart

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train XGBoost

```bash
python -m src.train --config config.yaml --model xgboost
```

## Train LSTM

```bash
python -m src.train --config config.yaml --model lstm
```

## Run Budget-Constrained Optimization

```bash
python -m src.threshold_optimization --config config.yaml
```

## Run SHAP Interpretability

```bash
python -m src.interpretability_shap --config config.yaml
```

---

# Modeling Approaches

## XGBoost (Feature-Engineered Baseline)

- Rolling window statistics
- Delta features
- Standardization
- Fast, interpretable, strong ranking baseline
- SHAP-compatible

## LSTM (Sequence Model)

- Sliding window temporal modeling
- Batch training
- GPU-compatible
- Captures sequential patterns

---

# Constraint-Based Optimization

Operational constraints are modeled explicitly:

- Risk threshold: `RUL < T`
- Budget constraint: flag only top X%
- Optional FNR constraint

Separation of:

1. Risk Model (continuous scoring)
2. Decision Policy (capacity-based flagging)

This mirrors fraud systems where investigation capacity or decline rate is capped.

---

# Explainability & Governance

## SHAP-Based Interpretability

- Global feature importance via TreeExplainer
- Deterministic sampling
- Top feature drivers exported as JSON
- SHAP summary plot saved to results

## Governance Artifacts

Included templates:

- docs/GOVERNANCE.md
- docs/MODEL_CARD.md
- docs/DATA_CARD.md

Governance features:

- Config-driven runs
- Fixed seeds
- Entity-level train/test split
- Persisted artifacts
- Explainability coverage metrics
- Policy separation

---

# Evaluation Metrics

Regression:
- RMSE

Ranking:
- Average Precision (PR AUC)

Under Budget Constraint:
- Precision
- Recall
- False Negative Rate (FNR)
- Lift vs budget fraction

---

# Transferability to Fraud Systems

| CMAPSS Concept | Fraud Equivalent |
|---------------|------------------|
| Remaining Useful Life | Risk score proxy |
| Engine ID | Account / Customer |
| Maintenance budget | Investigation capacity |
| Degradation trend | Behavioral drift |
| Risk ranking | Transaction prioritization |

Core concept:

Continuous risk modeling + constrained decision allocation + explainability governance.

---

# Engineering Principles Demonstrated

- Modular codebase
- Config-driven reproducibility
- No data leakage
- Batch processing
- Clear separation of concerns
- Artifact persistence
- Explainability-first design
- Governance-ready documentation
