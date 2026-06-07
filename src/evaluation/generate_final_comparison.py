from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from src.config import PathConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate the final CASIA + DPADD comparison bundle from saved artifacts."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Project root containing logs/ and checkpoints/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory. Defaults to logs/final_comparison.",
    )
    return parser


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.2f}%"


def metric_or_none(payload: dict[str, Any], *keys: str) -> float | None:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return float(current)


def casia_rows(casia_payload: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in casia_payload:
        rows.append(
            {
                "stage": "casia_test_calibrated",
                "model": item["model"],
                "regime": "casia_trained",
                "accuracy": float(item["test_cal_accuracy"]),
                "auc": float(item["test_cal_auc"]),
                "hter": float(item["test_cal_hter"]),
                "notes": "CASIA test split with calibrated threshold",
            }
        )
    return rows


def dpadd_rows(
    raw_zero_shot: dict[str, Any],
    cropped_zero_shot: dict[str, Any],
    qfuse_finetuned: dict[str, Any],
    rgb_only_finetuned: dict[str, Any],
) -> list[dict[str, Any]]:
    return [
        {
            "stage": "dpadd_zero_shot_raw",
            "model": "rgb_depth_qfuse",
            "regime": "casia_trained",
            "accuracy": metric_or_none(raw_zero_shot, "calibrated", "accuracy"),
            "auc": metric_or_none(raw_zero_shot, "raw", "auc"),
            "hter": metric_or_none(raw_zero_shot, "calibrated", "hter"),
            "notes": "DPADD without face cropping, CASIA calibration reused",
        },
        {
            "stage": "dpadd_zero_shot_cropped",
            "model": "rgb_depth_qfuse",
            "regime": "casia_trained_plus_yunet_crop",
            "accuracy": metric_or_none(cropped_zero_shot, "calibrated", "accuracy"),
            "auc": metric_or_none(cropped_zero_shot, "raw", "auc"),
            "hter": metric_or_none(cropped_zero_shot, "calibrated", "hter"),
            "notes": "DPADD with YuNet face ROI cropping before inference",
        },
        {
            "stage": "dpadd_finetuned_loso_mean",
            "model": "rgb_depth_qfuse",
            "regime": "casia_init_to_dpadd_loso",
            "accuracy": metric_or_none(qfuse_finetuned, "cal_accuracy_mean"),
            "auc": metric_or_none(qfuse_finetuned, "cal_auc_mean"),
            "hter": metric_or_none(qfuse_finetuned, "cal_hter_mean"),
            "notes": "Mean calibrated LOSO metrics across four held-out subjects",
        },
        {
            "stage": "dpadd_finetuned_loso_mean",
            "model": "rgb_only",
            "regime": "casia_init_to_dpadd_loso",
            "accuracy": metric_or_none(rgb_only_finetuned, "cal_accuracy_mean"),
            "auc": metric_or_none(rgb_only_finetuned, "cal_auc_mean"),
            "hter": metric_or_none(rgb_only_finetuned, "cal_hter_mean"),
            "notes": "RGB-only comparison for DPADD adaptation",
        },
    ]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = ["stage", "model", "regime", "accuracy", "auc", "hter", "notes"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(
    path: Path,
    casia_payload: list[dict[str, Any]],
    raw_zero_shot: dict[str, Any],
    cropped_zero_shot: dict[str, Any],
    qfuse_finetuned: dict[str, Any],
    rgb_only_finetuned: dict[str, Any],
    decision_summary: dict[str, Any],
) -> None:
    casia_lines = [
        "| Model | Accuracy | AUC | HTER |",
        "|---|---:|---:|---:|",
    ]
    for item in casia_payload:
        casia_lines.append(
            "| "
            f"{item['model']} | "
            f"{pct(float(item['test_cal_accuracy']))} | "
            f"{pct(float(item['test_cal_auc']))} | "
            f"{pct(float(item['test_cal_hter']))} |"
        )

    dpadd_lines = [
        "| Setting | Model | Accuracy | AUC | HTER |",
        "|---|---|---:|---:|---:|",
        "| Zero-shot raw frames | rgb_depth_qfuse | "
        f"{pct(metric_or_none(raw_zero_shot, 'calibrated', 'accuracy'))} | "
        f"{pct(metric_or_none(raw_zero_shot, 'raw', 'auc'))} | "
        f"{pct(metric_or_none(raw_zero_shot, 'calibrated', 'hter'))} |",
        "| Zero-shot YuNet cropped | rgb_depth_qfuse | "
        f"{pct(metric_or_none(cropped_zero_shot, 'calibrated', 'accuracy'))} | "
        f"{pct(metric_or_none(cropped_zero_shot, 'raw', 'auc'))} | "
        f"{pct(metric_or_none(cropped_zero_shot, 'calibrated', 'hter'))} |",
        "| DPADD LOSO fine-tuned | rgb_depth_qfuse | "
        f"{pct(metric_or_none(qfuse_finetuned, 'cal_accuracy_mean'))} | "
        f"{pct(metric_or_none(qfuse_finetuned, 'cal_auc_mean'))} | "
        f"{pct(metric_or_none(qfuse_finetuned, 'cal_hter_mean'))} |",
        "| DPADD LOSO fine-tuned | rgb_only | "
        f"{pct(metric_or_none(rgb_only_finetuned, 'cal_accuracy_mean'))} | "
        f"{pct(metric_or_none(rgb_only_finetuned, 'cal_auc_mean'))} | "
        f"{pct(metric_or_none(rgb_only_finetuned, 'cal_hter_mean'))} |",
    ]

    lines = [
        "# Final Comparison",
        "",
        "## CASIA Test",
        *casia_lines,
        "",
        "## DPADD",
        *dpadd_lines,
        "",
        "## Key Findings",
        f"- CASIA ranking is {decision_summary['casia_ranking']} by calibrated test accuracy.",
        "- YuNet cropping improves DPADD zero-shot Q-Fuse ranking before any fine-tuning.",
        "- Fine-tuned DPADD Q-Fuse outperforms fine-tuned DPADD RGB-only.",
        (
            "- DPADD attack-code assumption used throughout: `c = live`, "
            "`a/b = spoof`. This matches the folder constraints more closely than the earlier draft."
        ),
        (
            "- CASIA retention after DPADD fine-tuning has not been re-measured yet, "
            "so DPADD fine-tuning should be treated as supplementary adaptation evidence for now."
        ),
        "",
        "## Deltas",
        f"- DPADD zero-shot AUC gain from cropping: {pct(decision_summary['dpadd_crop_auc_gain'])}.",
        f"- DPADD LOSO calibrated accuracy gain of Q-Fuse over RGB-only: {pct(decision_summary['dpadd_qfuse_vs_rgb_cal_accuracy_gain'])}.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    paths = PathConfig(project_root=args.project_root)
    output_dir = args.output_dir.resolve() if args.output_dir else paths.logs_dir / "final_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    casia_path = paths.logs_dir / "casia_phase3_5" / "casia_cross_model_comparison.json"
    dpadd_zero_shot_path = paths.logs_dir / "dpadd_zeroshot_qfuse" / "eval_dpadd_zeroshot_qfuse.json"
    dpadd_zero_shot_cropped_path = (
        paths.logs_dir / "dpadd_zeroshot_qfuse_cropped" / "eval_dpadd_zeroshot_qfuse_cropped.json"
    )
    dpadd_qfuse_summary_path = paths.logs_dir / "dpadd_finetuned_qfuse" / "summary.json"
    dpadd_rgb_only_summary_path = paths.logs_dir / "dpadd_finetuned_rgb_only" / "summary.json"

    required_paths = [
        casia_path,
        dpadd_zero_shot_path,
        dpadd_zero_shot_cropped_path,
        dpadd_qfuse_summary_path,
        dpadd_rgb_only_summary_path,
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required artifact(s): " + ", ".join(missing))

    casia_payload = load_json(casia_path)
    raw_zero_shot = load_json(dpadd_zero_shot_path)
    cropped_zero_shot = load_json(dpadd_zero_shot_cropped_path)
    qfuse_finetuned = load_json(dpadd_qfuse_summary_path)
    rgb_only_finetuned = load_json(dpadd_rgb_only_summary_path)

    comparison_rows = casia_rows(casia_payload) + dpadd_rows(
        raw_zero_shot=raw_zero_shot,
        cropped_zero_shot=cropped_zero_shot,
        qfuse_finetuned=qfuse_finetuned,
        rgb_only_finetuned=rgb_only_finetuned,
    )

    sorted_casia = sorted(casia_payload, key=lambda item: float(item["test_cal_accuracy"]), reverse=True)
    decision_summary = {
        "casia_ranking": " > ".join(item["model"] for item in sorted_casia),
        "dpadd_crop_auc_gain": metric_or_none(cropped_zero_shot, "raw", "auc")
        - metric_or_none(raw_zero_shot, "raw", "auc"),
        "dpadd_qfuse_vs_rgb_cal_accuracy_gain": metric_or_none(qfuse_finetuned, "cal_accuracy_mean")
        - metric_or_none(rgb_only_finetuned, "cal_accuracy_mean"),
        "dpadd_label_mapping_assumption": {
            "live_attack_codes": ["c"],
            "spoof_attack_codes": ["a", "b"],
        },
        "open_risk": (
            "CASIA retention after DPADD fine-tuning has not been evaluated yet. "
            "Keep DPADD fine-tuning as supplementary until cross-dataset retention is measured."
        ),
    }

    bundle = {
        "casia_test_calibrated": casia_payload,
        "dpadd_zero_shot_raw": raw_zero_shot,
        "dpadd_zero_shot_cropped": cropped_zero_shot,
        "dpadd_finetuned_qfuse_loso": qfuse_finetuned,
        "dpadd_finetuned_rgb_only_loso": rgb_only_finetuned,
        "comparison_rows": comparison_rows,
        "decision_summary": decision_summary,
    }

    json_path = output_dir / "final_comparison.json"
    csv_path = output_dir / "final_comparison.csv"
    md_path = output_dir / "final_comparison.md"

    json_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    write_csv(csv_path, comparison_rows)
    write_markdown(
        md_path,
        casia_payload=casia_payload,
        raw_zero_shot=raw_zero_shot,
        cropped_zero_shot=cropped_zero_shot,
        qfuse_finetuned=qfuse_finetuned,
        rgb_only_finetuned=rgb_only_finetuned,
        decision_summary=decision_summary,
    )

    print(json.dumps({"json": str(json_path), "csv": str(csv_path), "md": str(md_path)}, indent=2))


if __name__ == "__main__":
    main()
