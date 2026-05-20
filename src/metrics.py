from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def classification_metrics(y_true, y_prob, top_k: float = 0.20) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        f"recall_at_top_{int(top_k * 100)}pct": recall_at_top_k(y_true, y_prob, top_k),
        f"precision_at_top_{int(top_k * 100)}pct": precision_at_top_k(y_true, y_prob, top_k),
    }


def _as_2d(a) -> np.ndarray:
    arr = np.asarray(a, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def regression_metrics(y_true, y_pred, target_names: list[str] | None = None) -> dict[str, float]:
    y_true = _as_2d(y_true)
    y_pred = _as_2d(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true.shape}, y_pred={y_pred.shape}")

    if target_names is None:
        target_names = [f"target_{i}" for i in range(y_true.shape[1])]

    per_target_mae = mean_absolute_error(y_true, y_pred, multioutput="raw_values")
    per_target_mse = mean_squared_error(y_true, y_pred, multioutput="raw_values")
    per_target_rmse = np.sqrt(per_target_mse)
    per_target_r2 = r2_score(y_true, y_pred, multioutput="raw_values")

    metrics: dict[str, float] = {
        "mean_mae": float(np.mean(per_target_mae)),
        "mean_rmse": float(np.mean(per_target_rmse)),
        "mean_r2": float(np.mean(per_target_r2)),
    }

    for i, name in enumerate(target_names):
        metrics[f"{name}_mae"] = float(per_target_mae[i])
        metrics[f"{name}_rmse"] = float(per_target_rmse[i])
        metrics[f"{name}_r2"] = float(per_target_r2[i])

    return metrics


def recall_at_top_k(y_true, scores, k: float) -> float:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores)
    n_top = max(1, int(np.ceil(len(scores) * k)))
    idx = np.argsort(scores)[::-1][:n_top]
    positives = y_true.sum()
    return float(y_true[idx].sum() / positives) if positives > 0 else 0.0


def precision_at_top_k(y_true, scores, k: float) -> float:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores)
    n_top = max(1, int(np.ceil(len(scores) * k)))
    idx = np.argsort(scores)[::-1][:n_top]
    return float(y_true[idx].mean())
