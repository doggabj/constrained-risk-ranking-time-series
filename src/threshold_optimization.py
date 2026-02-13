from __future__ import annotations
import argparse
from pathlib import Path
import yaml
import numpy as np
import matplotlib.pyplot as plt

from .utils import ensure_dir, save_json
from .evaluate import make_risk_labels, budget_flagging, classification_metrics, pr_metrics

def risk_score_from_rul_pred(y_pred_rul: np.ndarray) -> np.ndarray:
    # Higher risk = smaller predicted RUL.
    return -y_pred_rul.astype(np.float32)

def optimize_threshold_and_budget(y_true_rul: np.ndarray, y_pred_rul: np.ndarray, thresholds: np.ndarray,
                                 budget_fraction: float, fnr_constraint: float | None = None):
    best = None
    best_score = -1.0
    for thr in thresholds:
        y_true = make_risk_labels(y_true_rul, thr)
        scores = risk_score_from_rul_pred(y_pred_rul)
        flags = budget_flagging(scores, budget_fraction)

        m = classification_metrics(y_true, flags)
        # Objective: maximize recall under optional FNR constraint, break ties with precision
        if fnr_constraint is not None and m["fnr"] > fnr_constraint:
            continue
        score = m["recall"] + 0.01 * m["precision"]
        if score > best_score:
            best_score = score
            best = {"threshold": float(thr), "budget_fraction": float(budget_fraction), **m}
    return best

def plot_pr(y_true_bin: np.ndarray, risk_scores: np.ndarray, out_path: Path, title: str):
    m = pr_metrics(y_true_bin, risk_scores)
    p = np.array(m["pr_points"]["precision"])
    r = np.array(m["pr_points"]["recall"])

    plt.figure()
    plt.plot(r, p)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    return m

def plot_lift(y_true_bin: np.ndarray, risk_scores: np.ndarray, out_path: Path, title: str):
    # simple "lift-style" curve: recall vs budget fraction
    order = np.argsort(-risk_scores)
    y = y_true_bin[order]
    n = len(y)
    budgets = np.linspace(0.05, 0.5, 10)
    recalls = []
    for b in budgets:
        k = max(1, int(np.ceil(n*b)))
        tp = y[:k].sum()
        total_pos = y.sum() + 1e-9
        recalls.append(tp/total_pos)

    plt.figure()
    plt.plot(budgets, recalls, marker="o")
    plt.xlabel("Budget fraction flagged")
    plt.ylabel("Recall captured")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    return {"budgets": budgets.tolist(), "recall": [float(x) for x in recalls]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    out_dir = ensure_dir(cfg["project"]["out_dir"])
    plot_dir = ensure_dir(out_dir / "plots")

    opt_cfg = cfg["optimization"]
    budget = float(opt_cfg["budget_fraction"])
    fnr_constraint = opt_cfg.get("fnr_constraint", None)
    if fnr_constraint is not None:
        fnr_constraint = float(fnr_constraint)

    # pick whichever predictions exist
    bundles = []
    for name in ["xgboost", "lstm"]:
        y_path = out_dir / f"{name}_y.npy"
        p_path = out_dir / f"{name}_pred.npy"
        if y_path.exists() and p_path.exists():
            bundles.append((name, np.load(y_path), np.load(p_path)))

    if not bundles:
        raise RuntimeError("No prediction artifacts found in results/. Run train.py first.")

    summary = {}
    for name, y_true_rul, y_pred_rul in bundles:
        thresholds = np.linspace(5, 40, 36)
        best = optimize_threshold_and_budget(y_true_rul, y_pred_rul, thresholds, budget, fnr_constraint)
        summary[name] = {"best_under_budget": best}

        # PR + lift plots under best threshold (or config threshold)
        thr = best["threshold"] if best else float(opt_cfg["rul_risk_threshold"])
        y_true_bin = make_risk_labels(y_true_rul, thr)
        scores = risk_score_from_rul_pred(y_pred_rul)

        pr = plot_pr(y_true_bin, scores, plot_dir / f"pr_{name}.png", f"PR curve ({name}) @ RUL<thr={thr:.1f}")
        lift = plot_lift(y_true_bin, scores, plot_dir / f"lift_{name}.png", f"Lift ({name}) @ RUL<thr={thr:.1f}")
        summary[name]["pr"] = {"average_precision": pr["average_precision"]}
        summary[name]["lift"] = lift

    # merge into metrics.json
    import json
    metrics_path = out_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics["optimization"] = summary
    save_json(metrics, metrics_path)

    print(f"[OK] Optimization summary saved to {metrics_path}")
    print(f"Plots saved to {plot_dir}")

if __name__ == "__main__":
    main()
