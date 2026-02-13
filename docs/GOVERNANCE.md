# Model Governance (Fraud / Risk Scoring)

This repo includes governance-minded artifacts and patterns commonly expected in bank / fraud environments.

## Artifacts produced per run
- `results/metrics.json` — regression + constrained-decision metrics
- `results/plots/*` — PR/lift + SHAP plots
- `results/xgb_artifacts.joblib` / `results/lstm_artifacts.pt` — versioned model artifacts
- `results/shap_top_features_xgboost.json` — global explainability report
- `results/governance_explainability_metrics.json` — coverage & concentration metrics

## Controls and best practices
### 1) Reproducibility
- config-driven runs (`config.yaml`)
- fixed seeds (`project.seed`)
- entity-level split to reduce leakage (unit-based split)

### 2) Explainability (investigator trust)
Run:
```bash
python -m src.interpretability_shap --config config.yaml
```
Outputs include a SHAP summary plot and top feature attributions.

### 3) Decision policy separation
We explicitly separate:
- **scoring model** (produces risk scores)
- **policy** (flags top X% under a capacity constraint)

This mirrors fraud systems where decline/review capacity is fixed and policy tuning is governed.

### 4) Audit logging (recommended extension)
In production, log per decision:
- model version/hash
- config hash
- threshold/budget parameters
- top drivers (e.g., SHAP top features)
- downstream outcomes
