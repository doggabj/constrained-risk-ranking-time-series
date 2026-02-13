from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

@dataclass
class FeatureConfig:
    rolling_window: int = 5
    add_deltas: bool = True
    standardize: bool = True

def add_rolling_features(df: pd.DataFrame, unit_col: str, time_col: str, sensor_cols: List[str], w: int) -> pd.DataFrame:
    out = df.copy()
    g = out.groupby(unit_col, sort=False)
    for c in sensor_cols:
        out[f"{c}_roll_mean"] = g[c].rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
        out[f"{c}_roll_std"]  = g[c].rolling(w, min_periods=1).std().reset_index(level=0, drop=True).fillna(0.0)
    return out

def add_delta_features(df: pd.DataFrame, unit_col: str, sensor_cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    g = out.groupby(unit_col, sort=False)
    for c in sensor_cols:
        out[f"{c}_delta"] = g[c].diff().fillna(0.0)
    return out

def make_tabular_dataset(df: pd.DataFrame, unit_col: str, time_col: str, target_col: str,
                         sensor_cols: List[str], cfg: FeatureConfig):
    feat_df = df.copy()
    feat_df = add_rolling_features(feat_df, unit_col, time_col, sensor_cols, cfg.rolling_window)
    if cfg.add_deltas:
        feat_df = add_delta_features(feat_df, unit_col, sensor_cols)

    # Use all rows as samples (time-step level regression) for a stronger baseline.
    feature_cols = [c for c in feat_df.columns if c not in [target_col]]
    # drop identifiers from features
    feature_cols = [c for c in feature_cols if c not in [unit_col, time_col]]
    X = feat_df[feature_cols].to_numpy(dtype=np.float32)
    y = feat_df[target_col].to_numpy(dtype=np.float32)

    scaler = None
    if cfg.standardize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X).astype(np.float32)

    meta = {"feature_cols": feature_cols}
    return X, y, scaler, meta

def make_lstm_windows(df: pd.DataFrame, unit_col: str, time_col: str, target_col: str,
                      sensor_cols: List[str], seq_len: int, standardize: bool = True):
    # Build fixed-length windows; label = RUL at window end.
    df = df.sort_values([unit_col, time_col]).reset_index(drop=True)
    X_list, y_list, unit_list = [], [], []

    # Standardize sensors globally (train-only standardization should be applied in train.py)
    sensors = df[sensor_cols].to_numpy(dtype=np.float32)
    mean = sensors.mean(axis=0, keepdims=True)
    std = sensors.std(axis=0, keepdims=True) + 1e-6
    sensors_z = (sensors - mean) / std if standardize else sensors
    df_s = df.copy()
    df_s[sensor_cols] = sensors_z

    for unit, g in df_s.groupby(unit_col, sort=False):
        arr = g[sensor_cols].to_numpy(dtype=np.float32)
        rul = g[target_col].to_numpy(dtype=np.float32)
        if len(g) < seq_len:
            continue
        for i in range(seq_len-1, len(g)):
            X_list.append(arr[i-seq_len+1:i+1])
            y_list.append(rul[i])
            unit_list.append(unit)

    X = np.stack(X_list, axis=0) if X_list else np.empty((0, seq_len, len(sensor_cols)), dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    meta = {"sensor_cols": sensor_cols, "mean": mean.squeeze().tolist(), "std": std.squeeze().tolist()}
    return X, y, meta
