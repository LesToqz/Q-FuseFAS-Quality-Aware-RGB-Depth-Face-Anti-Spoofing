from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.metrics import compute_classification_metrics


VALID_METHODS = ("eer", "min_hter", "youden")


def _candidate_thresholds(y_score: np.ndarray) -> np.ndarray:
    unique_scores = np.unique(np.asarray(y_score, dtype=np.float32))
    candidates = np.concatenate(
        (
            np.array([0.0], dtype=np.float32),
            unique_scores,
            np.array([1.0], dtype=np.float32),
        )
    )
    return np.unique(np.clip(candidates, 0.0, 1.0))


def metrics_at_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_pred = (np.asarray(y_score, dtype=np.float32) >= float(threshold)).astype(np.int64)
    return compute_classification_metrics(y_true=y_true, y_pred=y_pred, y_score=y_score)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    method: str = "min_hter",
) -> dict[str, Any]:
    if method not in VALID_METHODS:
        raise ValueError(f"Unsupported threshold calibration method {method!r}. Use one of {VALID_METHODS}.")

    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float32)
    if y_true.shape[0] != y_score.shape[0]:
        raise ValueError("y_true and y_score must contain the same number of samples.")
    if y_true.size == 0:
        raise ValueError("Cannot calibrate threshold with an empty validation set.")
    if np.unique(y_true).size < 2:
        raise ValueError("Cannot calibrate threshold unless both classes are present.")

    total = int(y_true.size)
    total_spoof = int((y_true == 1).sum())
    total_live = int((y_true == 0).sum())
    sorted_order = np.argsort(y_score)
    sorted_scores = y_score[sorted_order]
    sorted_spoof = (y_true[sorted_order] == 1).astype(np.int64)
    sorted_live = (y_true[sorted_order] == 0).astype(np.int64)
    cumulative_spoof = np.concatenate((np.array([0], dtype=np.int64), np.cumsum(sorted_spoof)))
    cumulative_live = np.concatenate((np.array([0], dtype=np.int64), np.cumsum(sorted_live)))

    best_threshold = 0.5
    best_objective: tuple[float, ...] | None = None

    for threshold in _candidate_thresholds(y_score):
        split_index = int(np.searchsorted(sorted_scores, threshold, side="left"))
        tp = total_spoof - int(cumulative_spoof[split_index])
        fp = total_live - int(cumulative_live[split_index])
        fn = total_spoof - tp
        tn = total_live - fp
        far = fn / max(total_spoof, 1)
        frr = fp / max(total_live, 1)
        hter = 0.5 * (far + frr)
        accuracy = (tp + tn) / max(total, 1)
        youden = (1.0 - far) - frr

        if method == "eer":
            objective = (abs(far - frr), hter, -accuracy)
        elif method == "min_hter":
            objective = (hter, abs(far - frr), -accuracy)
        else:
            objective = (-youden, hter, -accuracy)

        if best_objective is None or objective < best_objective:
            best_objective = objective
            best_threshold = float(threshold)

    if best_objective is None:
        raise RuntimeError("Threshold calibration failed to evaluate any candidate thresholds.")

    best_metrics = metrics_at_threshold(y_true=y_true, y_score=y_score, threshold=best_threshold)

    return {
        "method": method,
        "threshold": best_threshold,
        "metrics": best_metrics,
        "eer_estimate": 0.5 * (float(best_metrics["far"]) + float(best_metrics["frr"])),
        "score_summary": {
            "min": float(np.min(y_score)),
            "max": float(np.max(y_score)),
            "mean": float(np.mean(y_score)),
            "live_mean": float(np.mean(y_score[y_true == 0])),
            "spoof_mean": float(np.mean(y_score[y_true == 1])),
        },
    }


def calibration_path_for_checkpoint(checkpoint_path: Path) -> Path:
    return Path(checkpoint_path).with_name("calibration.json")


def save_calibration_payload(checkpoint_path: Path, payload: dict[str, Any]) -> Path:
    calibration_path = calibration_path_for_checkpoint(checkpoint_path)
    calibration_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return calibration_path


def load_calibration_payload(
    checkpoint_path: Path,
    checkpoint: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if checkpoint and isinstance(checkpoint.get("calibration"), dict):
        return checkpoint["calibration"]

    calibration_path = calibration_path_for_checkpoint(checkpoint_path)
    if calibration_path.exists():
        return json.loads(calibration_path.read_text(encoding="utf-8"))
    return None
