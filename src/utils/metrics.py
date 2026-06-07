from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
    roc_auc_score,
)


def _tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> float:
    try:
        fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=1)
    except ValueError:
        return float("nan")

    eligible = tpr[fpr <= target_fpr]
    if eligible.size == 0:
        return 0.0
    return float(np.max(eligible))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float32)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    live_total = int(cm[0].sum())
    spoof_total = int(cm[1].sum())
    far = float(cm[1, 0] / max(spoof_total, 1))
    frr = float(cm[0, 1] / max(live_total, 1))
    hter = 0.5 * (far + frr)
    apcer = far
    npcer = frr
    acer = hter

    try:
        auc = float(roc_auc_score(y_true, y_score))
    except ValueError:
        auc = float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": auc,
        "far": far,
        "frr": frr,
        "hter": hter,
        "apcer": apcer,
        "npcer": npcer,
        "acer": acer,
        "tpr_at_fpr_1e_2": _tpr_at_fpr(y_true, y_score, 1e-2),
        "tpr_at_fpr_1e_3": _tpr_at_fpr(y_true, y_score, 1e-3),
        "tpr_at_fpr_1e_4": _tpr_at_fpr(y_true, y_score, 1e-4),
        "confusion_matrix": cm.astype(int).tolist(),
        "support": {
            "live": live_total,
            "spoof": spoof_total,
        },
    }
