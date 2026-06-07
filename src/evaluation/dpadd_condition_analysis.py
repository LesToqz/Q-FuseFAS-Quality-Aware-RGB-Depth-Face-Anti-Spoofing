from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning

from src.utils.metrics import compute_classification_metrics

GROUP_COLUMNS = ("distance", "attack_type", "background", "position")


def _build_group_rows(frame: pd.DataFrame, *, group_by: str, prediction_column: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group_value, group_df in frame.groupby(group_by, sort=True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UndefinedMetricWarning)
            metrics = compute_classification_metrics(
                y_true=group_df["label"].to_numpy(),
                y_pred=group_df[prediction_column].to_numpy(),
                y_score=group_df["score"].to_numpy(),
            )
        row = {
            "group_by": group_by,
            "group_value": group_value,
            "prediction_mode": prediction_column,
            "num_samples": int(len(group_df)),
            "num_subjects": int(group_df["subject_id"].nunique()),
            "live_samples": int((group_df["label"] == 0).sum()),
            "spoof_samples": int((group_df["label"] == 1).sum()),
            "qdepth_mean": float(group_df["qdepth"].mean()) if "qdepth" in group_df.columns else None,
            **metrics,
        }
        rows.append(row)
    return rows


def build_condition_analysis(predictions: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    prediction_columns = ["raw_pred"]
    if "calibrated_pred" in predictions.columns:
        prediction_columns.append("calibrated_pred")
    if "qdepth_reject_raw_pred" in predictions.columns:
        prediction_columns.append("qdepth_reject_raw_pred")
    if "qdepth_reject_calibrated_pred" in predictions.columns:
        prediction_columns.append("qdepth_reject_calibrated_pred")

    long_rows: list[dict[str, Any]] = []
    nested: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for group_by in GROUP_COLUMNS:
        nested[group_by] = {}
        for prediction_column in prediction_columns:
            rows = _build_group_rows(predictions, group_by=group_by, prediction_column=prediction_column)
            rows.sort(key=lambda item: (item["hter"], item["num_samples"]), reverse=True)
            nested[group_by][prediction_column] = rows
            long_rows.extend(rows)

    analysis_frame = pd.DataFrame(long_rows)
    payload = {
        "num_samples": int(len(predictions)),
        "prediction_columns": prediction_columns,
        "groups": nested,
    }
    return payload, analysis_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze DPADD predictions by condition.")
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictions = pd.read_csv(args.predictions_csv)
    payload, analysis_frame = build_condition_analysis(predictions)
    rendered = json.dumps(payload, indent=2)
    print(rendered)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        analysis_frame.to_csv(args.output_csv, index=False)


if __name__ == "__main__":
    main()
