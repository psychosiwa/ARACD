"""Fixed-threshold response metrics; no validation/test best-value selection."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def response_metrics(labels, predictions) -> dict:
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.asarray(predictions, dtype=np.float64).reshape(-1)
    if y.shape != p.shape or not y.size:
        raise ValueError("Metrics require equal, nonempty labels/predictions")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Non-finite metric input")
    if not np.isin(y, [0, 1]).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Expected binary responses and probabilities")
    # Exact historical threshold convention: strictly greater than 0.5.
    acc = float(np.mean((p > 0.5) == y))
    auc = float(roc_auc_score(y, p)) if np.unique(y).size == 2 else None
    mse = float(np.mean((p-y)**2))
    return {"acc": acc, "auc": auc, "rmse": float(np.sqrt(mse)), "mae": float(np.mean(np.abs(p-y))), "brier": mse, "n": int(y.size), "threshold": 0.5}


def selection_score(metrics: dict) -> float:
    """The historical valid (ACC+AUC)/2; require both validation classes."""
    if metrics["auc"] is None:
        raise ValueError("Validation AUC is undefined: include both response classes in validation")
    return (metrics["acc"] + metrics["auc"]) / 2.0