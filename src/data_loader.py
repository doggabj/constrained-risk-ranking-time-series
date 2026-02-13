from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any
import pandas as pd
import numpy as np

@dataclass
class DatasetSpec:
    path: str
    unit_col: str
    time_col: str
    target_col: str
    sensor_cols: List[str]
    train_frac: float = 0.7

def load_dataframe(spec: DatasetSpec) -> pd.DataFrame:
    df = pd.read_csv(spec.path)
    required = [spec.unit_col, spec.time_col, spec.target_col] + spec.sensor_cols
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df.sort_values([spec.unit_col, spec.time_col]).reset_index(drop=True)
    return df

def train_test_split_by_unit(df: pd.DataFrame, unit_col: str, train_frac: float, seed: int = 42
                             ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    units = df[unit_col].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(units)
    n_train = max(1, int(len(units) * train_frac))
    train_units = set(units[:n_train].tolist())
    train_df = df[df[unit_col].isin(train_units)].copy()
    test_df = df[~df[unit_col].isin(train_units)].copy()
    return train_df, test_df
