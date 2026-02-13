# Model Card (Template)

## Summary
- **Purpose:** Risk scoring and constrained triage under operational capacity limits
- **Inputs:** multivariate time-series per entity
- **Outputs:** continuous risk score + budget-constrained flag

## Models
- XGBoost (feature-engineered baseline)
- LSTM (sequence model)

## Metrics
- RMSE (regression proxy)
- Average Precision (ranking quality)
- Precision/Recall/FNR under budget constraint (top X% flagged)

## Explainability
- SHAP artifacts (XGBoost):
  - `results/plots/shap_summary_xgboost.png`
  - `results/shap_top_features_xgboost.json`

## Risks / limitations
- Domain shift: CMAPSS is a proxy domain; production fraud data differs.
- Policy risk: threshold/budget encode business decisions and must be governed and tested.
