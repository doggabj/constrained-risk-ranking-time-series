# Data Card (Template)

## Data type
- Entity-keyed time-series (e.g., account/customer/device)
- Observations over time with sensor/feature columns

## Labels
- Demo uses a supervised proxy target (RUL) and derives risk labels via thresholding.

## Quality checks (recommended)
- missingness rates per feature
- outlier / clipping rules
- drift monitoring (PSI/KS) over time
