from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def summarize_manifest(df: pd.DataFrame, split_name: str) -> dict[str, Any]:
    label_counts = (
        df["label"]
        .value_counts()
        .sort_index()
        .rename(index={0: "live", 1: "spoof"})
        .to_dict()
    )
    fake_attack_counts = (
        df.loc[df["label"] == 1, "attack_type"].value_counts().sort_index().to_dict()
    )
    frames_per_subject = df.groupby("subject_id").size()
    subject_count = int(df["subject_id"].nunique())
    capture_count = int(df.groupby(["subject_id", "capture_id"]).ngroups)

    return {
        "split": split_name,
        "samples": int(len(df)),
        "subjects": subject_count,
        "captures": capture_count,
        "labels": label_counts,
        "fake_attacks": fake_attack_counts,
        "frames_per_subject": {
            "min": int(frames_per_subject.min()),
            "max": int(frames_per_subject.max()),
            "mean": round(float(frames_per_subject.mean()), 3),
        },
    }


def build_split_report(manifests: dict[str, pd.DataFrame]) -> dict[str, Any]:
    summaries = {
        split: summarize_manifest(df, split)
        for split, df in manifests.items()
    }
    train_fake_attacks = set(
        manifests["train"].loc[manifests["train"]["label"] == 1, "attack_type"].unique()
    )
    val_fake_attacks = set(
        manifests["val"].loc[manifests["val"]["label"] == 1, "attack_type"].unique()
    )
    test_fake_attacks = set(
        manifests["test"].loc[manifests["test"]["label"] == 1, "attack_type"].unique()
    )
    train_subjects = set(manifests["train"]["subject_id"].unique())
    val_subjects = set(manifests["val"]["subject_id"].unique())
    test_subjects = set(manifests["test"]["subject_id"].unique())

    warnings: list[str] = []
    if not (train_fake_attacks & val_fake_attacks):
        warnings.append(
            "Train and validation spoof attack folders do not overlap in official CASIA-SURF p1."
        )
    if not (train_fake_attacks & test_fake_attacks):
        warnings.append(
            "Train and test spoof attack folders do not overlap in official CASIA-SURF p1."
        )
    if train_subjects & val_subjects or train_subjects & test_subjects or val_subjects & test_subjects:
        warnings.append("Subject overlap detected across splits.")
    else:
        warnings.append("Subjects are disjoint across train, validation, and test.")

    return {
        "summaries": summaries,
        "comparisons": {
            "train_fake_attacks": sorted(train_fake_attacks),
            "val_fake_attacks": sorted(val_fake_attacks),
            "test_fake_attacks": sorted(test_fake_attacks),
            "train_val_shared_subjects": len(train_subjects & val_subjects),
            "train_test_shared_subjects": len(train_subjects & test_subjects),
            "val_test_shared_subjects": len(val_subjects & test_subjects),
        },
        "warnings": warnings,
    }


def save_split_report(report: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")


def load_split_report(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def format_split_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    for split, summary in report["summaries"].items():
        lines.append(
            f"{split}: samples={summary['samples']} subjects={summary['subjects']} "
            f"labels={summary['labels']} fake_attacks={summary['fake_attacks']}"
        )
    for warning in report["warnings"]:
        lines.append(f"warning: {warning}")
    return "\n".join(lines)

