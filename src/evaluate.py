from __future__ import annotations
from typing import Dict, Any, Tuple
import numpy as np
from sklearn.metrics import precision_recall_curve, average_precision_score, roc_auc_score, confusion_matrix

def make_risk_labels(y_rul: np.ndarray, threshold: float) -> np.ndarray:
    return (y_rul < threshold).astype(int)

def budget_flagging(risk_scores: np.ndarray, budget_fraction: float) -> np.ndarray:
    """Flag top X% most risky (higher score = higher risk)."""
    n = len(risk_scores)
    k = max(1, int(np.ceil(n * budget_fraction)))
    idx = np.argsort(-risk_scores)[:k]
    flags = np.zeros(n, dtype=int)
    flags[idx] = 1
    return flags

def classification_metrics(y_true: np.ndarray, y_pred_flags: np.ndarray) -> Dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_flags, labels=[0,1]).ravel()
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    fnr = fn / (fn + tp + 1e-9)
    fpr = fp / (fp + tn + 1e-9)
    return {
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "fnr": float(fnr),
        "fpr": float(fpr),
    }

def pr_metrics(y_true: np.ndarray, risk_scores: np.ndarray) -> Dict[str, Any]:
    p, r, _ = precision_recall_curve(y_true, risk_scores)
    ap = average_precision_score(y_true, risk_scores) if len(np.unique(y_true)) > 1 else float("nan")
    return {"average_precision": float(ap), "pr_points": {"precision": p.tolist(), "recall": r.tolist()}}
