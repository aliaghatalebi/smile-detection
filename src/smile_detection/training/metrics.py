import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    eps = 1e-7
    p = np.clip(y_prob, eps, 1 - eps)
    return {
        "loss": float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def find_best_threshold(y_true, y_prob) -> float:
    """Pick the accuracy-maximising threshold. Call it on VALIDATION data only."""
    y_true = np.asarray(y_true).astype(int)
    grid = np.linspace(0.2, 0.8, 61)
    scores = np.array([accuracy_score(y_true, np.asarray(y_prob) >= t) for t in grid])
    return float(np.median(grid[scores == scores.max()]))