from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score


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


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred, squared=False)),
        "r2": float(r2_score(y_true, y_pred)),
    }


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
