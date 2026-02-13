from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict
import xgboost as xgb

@dataclass
class XGBConfig:
    n_estimators: int = 300
    max_depth: int = 4
    learning_rate: float = 0.05
    subsample: float = 0.9
    colsample_bytree: float = 0.9
    reg_lambda: float = 1.0

def build_model(cfg: XGBConfig) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        learning_rate=cfg.learning_rate,
        subsample=cfg.subsample,
        colsample_bytree=cfg.colsample_bytree,
        reg_lambda=cfg.reg_lambda,
        objective="reg:squarederror",
        n_jobs=-1,
        random_state=42,
    )
