from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import joblib
import matplotlib.pyplot as plt
import shap

from .data_loader import DatasetSpec, load_dataframe, train_test_split_by_unit
from .feature_engineering import FeatureConfig, add_rolling_features, add_delta_features
from .utils import ensure_dir, save_json, set_seed

def build_tabular_features(df: pd.DataFrame, spec: DatasetSpec, feat_cfg: FeatureConfig, feature_cols: list[str]):
    feat = df.copy()
    feat = add_rolling_features(feat, spec.unit_col, spec.time_col, spec.sensor_cols, feat_cfg.rolling_window)
    if feat_cfg.add_deltas:
        feat = add_delta_features(feat, spec.unit_col, spec.sensor_cols)

    X = feat[feature_cols].to_numpy(dtype=np.float32)
    y = feat[spec.target_col].to_numpy(dtype=np.float32)
    return X, y

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max_rows", type=int, default=2500, help="Max rows for SHAP computation (sampled).")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    set_seed(int(cfg["project"]["seed"]))

    out_dir = ensure_dir(cfg["project"]["out_dir"])
    plot_dir = ensure_dir(out_dir / "plots")

    art_path = out_dir / "xgb_artifacts.joblib"
    if not art_path.exists():
        raise RuntimeError("Missing xgb_artifacts.joblib. Train XGBoost first: python -m src.train --model xgboost")

    bundle = joblib.load(art_path)
    model = bundle["model"]
    scaler = bundle["scaler"]
    meta = bundle["meta"]

    spec = DatasetSpec(**cfg["data"])
    feat_cfg = FeatureConfig(**cfg["features"])

    df = load_dataframe(spec)
    _train_df, test_df = train_test_split_by_unit(df, spec.unit_col, spec.train_frac, seed=int(cfg["project"]["seed"]))

    X_test, y_test = build_tabular_features(test_df, spec, feat_cfg, meta["feature_cols"])
    if scaler is not None:
        X_test = scaler.transform(X_test).astype(np.float32)

    n = len(X_test)
    if n == 0:
        raise RuntimeError("No test rows after split. Increase data size or adjust train_frac.")

    # Deterministic sampling for governance
    idx = np.arange(n)
    rng = np.random.default_rng(int(cfg["project"]["seed"]))
    rng.shuffle(idx)
    idx = idx[: min(args.max_rows, n)]
    X_s = X_test[idx]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_s)  # (n, d)

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    p = mean_abs / (mean_abs.sum() + 1e-12)
    concentration = float(np.sum(p**2))  # higher => few features dominate

    top_idx = np.argsort(-mean_abs)[:20]
    top = [{"feature": meta["feature_cols"][i], "mean_abs_shap": float(mean_abs[i])} for i in top_idx]

    save_json(
        {
            "model": "xgboost",
            "n_rows_used": int(len(X_s)),
            "top_features_by_mean_abs_shap": top,
        },
        out_dir / "shap_top_features_xgboost.json",
    )

    # summary plot
    plt.figure()
    shap.summary_plot(shap_values, features=X_s, feature_names=meta["feature_cols"], show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(plot_dir / "shap_summary_xgboost.png", dpi=180)
    plt.close()

    save_json(
        {
            "n_total_test_rows": int(n),
            "n_rows_explained": int(len(X_s)),
            "explainability_coverage": float(len(X_s) / n),
            "importance_concentration": concentration,
        },
        out_dir / "governance_explainability_metrics.json",
    )

    print("[OK] SHAP artifacts saved:")
    print(f" - {out_dir / 'shap_top_features_xgboost.json'}")
    print(f" - {plot_dir / 'shap_summary_xgboost.png'}")
    print(f" - {out_dir / 'governance_explainability_metrics.json'}")

if __name__ == "__main__":
    main()
