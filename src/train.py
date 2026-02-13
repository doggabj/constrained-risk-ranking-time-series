from __future__ import annotations
import argparse
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm

from .utils import set_seed, ensure_dir, save_json, rmse
from .data_loader import DatasetSpec, load_dataframe, train_test_split_by_unit
from .feature_engineering import FeatureConfig, make_tabular_dataset, make_lstm_windows
from .model_xgboost import XGBConfig, build_model as build_xgb
from .model_lstm import LSTMConfig, LSTMRegressor

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", choices=["xgboost", "lstm"], required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    set_seed(int(cfg["project"]["seed"]))
    out_dir = ensure_dir(cfg["project"]["out_dir"])
    ensure_dir(out_dir / "plots")

    ds = DatasetSpec(**cfg["data"])
    df = load_dataframe(ds)
    train_df, test_df = train_test_split_by_unit(df, ds.unit_col, ds.train_frac, seed=int(cfg["project"]["seed"]))

    metrics = {"model": args.model}

    if args.model == "xgboost":
        feat_cfg = FeatureConfig(**cfg["features"])
        X_train, y_train, scaler, meta = make_tabular_dataset(
            train_df, ds.unit_col, ds.time_col, ds.target_col, ds.sensor_cols, feat_cfg
        )
        # build test with same feature columns and scaler
        # (rebuild feature frame and select columns from meta)
        from .feature_engineering import add_rolling_features, add_delta_features
        test_feat = test_df.copy()
        test_feat = add_rolling_features(test_feat, ds.unit_col, ds.time_col, ds.sensor_cols, feat_cfg.rolling_window)
        if feat_cfg.add_deltas:
            test_feat = add_delta_features(test_feat, ds.unit_col, ds.sensor_cols)
        X_test = test_feat[meta["feature_cols"]].to_numpy(dtype=np.float32)
        y_test = test_feat[ds.target_col].to_numpy(dtype=np.float32)
        if scaler is not None:
            X_test = scaler.transform(X_test).astype(np.float32)

        model = build_xgb(XGBConfig(**cfg["xgboost"]))
        model.fit(X_train, y_train)
        pred = model.predict(X_test).astype(np.float32)
        metrics["rmse"] = rmse(y_test, pred)

        # persist artifacts lightly
        import joblib
        joblib.dump({"model": model, "scaler": scaler, "meta": meta, "spec": ds.__dict__}, out_dir / "xgb_artifacts.joblib")

        # store predictions for optimization stage
        np.save(out_dir / "xgboost_pred.npy", pred)
        np.save(out_dir / "xgboost_y.npy", y_test)

    else:
        # LSTM
        lstm_cfg = LSTMConfig(**cfg["lstm"])

        # Train-only standardization parameters
        sensors_train = train_df[ds.sensor_cols].to_numpy(dtype=np.float32)
        mean = sensors_train.mean(axis=0, keepdims=True)
        std = sensors_train.std(axis=0, keepdims=True) + 1e-6

        def apply_z(df_):
            dfz = df_.copy()
            dfz[ds.sensor_cols] = ((dfz[ds.sensor_cols].to_numpy(dtype=np.float32) - mean) / std)
            return dfz

        train_z = apply_z(train_df)
        test_z = apply_z(test_df)

        X_train, y_train, _meta = make_lstm_windows(
            train_z, ds.unit_col, ds.time_col, ds.target_col, ds.sensor_cols, lstm_cfg.seq_len, standardize=False
        )
        X_test, y_test, _meta2 = make_lstm_windows(
            test_z, ds.unit_col, ds.time_col, ds.target_col, ds.sensor_cols, lstm_cfg.seq_len, standardize=False
        )

        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = LSTMRegressor(input_size=len(ds.sensor_cols), hidden_size=lstm_cfg.hidden_size,
                              num_layers=lstm_cfg.num_layers, dropout=lstm_cfg.dropout).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lstm_cfg.lr)
        loss_fn = nn.MSELoss()

        train_loader = DataLoader(
            TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
            batch_size=lstm_cfg.batch_size, shuffle=True, drop_last=False
        )
        test_loader = DataLoader(
            TensorDataset(torch.tensor(X_test), torch.tensor(y_test)),
            batch_size=256, shuffle=False, drop_last=False
        )

        for epoch in range(lstm_cfg.epochs):
            model.train()
            total = 0.0
            for xb, yb in train_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                opt.zero_grad()
                yhat = model(xb)
                loss = loss_fn(yhat, yb)
                loss.backward()
                opt.step()
                total += float(loss.item()) * len(xb)
            # simple progress
            _ = total / max(1, len(train_loader.dataset))

        model.eval()
        preds = []
        with torch.no_grad():
            for xb, _yb in test_loader:
                xb = xb.to(device)
                preds.append(model(xb).cpu().numpy())
        pred = np.concatenate(preds, axis=0).astype(np.float32)

        metrics["rmse"] = rmse(y_test, pred)

        # save artifacts
        torch.save({
            "state_dict": model.state_dict(),
            "mean": mean,
            "std": std,
            "spec": ds.__dict__,
            "lstm_cfg": lstm_cfg.__dict__,
        }, out_dir / "lstm_artifacts.pt")

        np.save(out_dir / "lstm_pred.npy", pred)
        np.save(out_dir / "lstm_y.npy", y_test)

    # merge into metrics.json (keep both models if run twice)
    metrics_path = out_dir / "metrics.json"
    if metrics_path.exists():
        allm = yaml.safe_load(metrics_path.read_text()) if metrics_path.suffix in [".yaml", ".yml"] else None
    else:
        allm = None

    # We store as JSON dict keyed by model name
    if metrics_path.exists():
        import json
        allm = json.loads(metrics_path.read_text())
    else:
        allm = {}
    allm[args.model] = metrics
    save_json(allm, metrics_path)

    print(f"[OK] {args.model} RMSE: {metrics['rmse']:.4f}")
    print(f"Saved to: {metrics_path}")

if __name__ == "__main__":
    main()
