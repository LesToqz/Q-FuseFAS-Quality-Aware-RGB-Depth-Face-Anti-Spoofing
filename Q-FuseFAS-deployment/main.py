from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.offline_frames import run_offline_frames_mode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Q-FuseFAS Raspberry Pi deployment pipeline.")
    default_frames_dir = Path(__file__).resolve().parent / "frames"
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "config" / "pipeline_config.json",
        help="Path to the deployment pipeline config JSON.",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit for test runs.")
    parser.add_argument(
        "--print-every",
        type=int,
        default=30,
        help="Print a short runtime summary every N processed frames.",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=None,
        help="Optional offline mode. Read paired files from this folder.",
    )
    parser.add_argument(
        "--sample",
        type=str,
        default=None,
        help="Optional offline sample selector, for example --sample sample1.",
    )
    parser.add_argument(
        "--results-json",
        type=Path,
        default=None,
        help="Optional path to save offline frame inference results as JSON.",
    )
    parser.add_argument(
        "--spoof-threshold",
        type=float,
        default=None,
        help="Optional runtime override for the spoof decision threshold.",
    )
    parser.add_argument(
        "--threshold-floor",
        type=float,
        default=None,
        help="Optional runtime minimum threshold floor for deployment tuning.",
    )
    args, unknown_args = parser.parse_known_args()
    sample_flags: list[str] = []
    remaining_unknown: list[str] = []
    for arg in unknown_args:
        if arg.startswith("--sample") and len(arg) > 2:
            sample_flags.append(arg[2:])
        else:
            remaining_unknown.append(arg)
    if remaining_unknown:
        parser.error(f"unrecognized arguments: {' '.join(remaining_unknown)}")
    if args.sample is not None and sample_flags:
        parser.error("use either --sample sample1 or the shorthand --sample1, not both")
    if len(sample_flags) > 1:
        parser.error("only one shorthand sample selector is supported at a time")
    args.sample_selector = args.sample if args.sample is not None else (sample_flags[0] if sample_flags else None)
    if args.sample_selector is not None and args.frames_dir is None:
        args.frames_dir = default_frames_dir
    return args


def load_pipeline_config(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    deployment_root = path.resolve().parents[1]

    def _resolve(section: str, key: str) -> None:
        section_payload = payload.get(section)
        if not isinstance(section_payload, dict):
            return
        relative_path = section_payload.get(key)
        if not relative_path:
            return
        resolved = deployment_root / str(relative_path)
        section_payload[key] = str(resolved.resolve())

    _resolve("face_detection", "model_path")
    _resolve("inference", "model_path")
    _resolve("decision", "calibration_path")
    _resolve("logging", "log_dir")
    _resolve("hard_case_collector", "output_dir")
    payload["_deployment_root"] = str(deployment_root)
    return payload


def build_pipeline(config: dict[str, Any]) -> Pipeline:
    from src.actuator import build_actuator
    from src.alignment import Aligner
    from src.camera import Camera
    from src.decision import DecisionLogic
    from src.face_detector import FaceDetector
    from src.hard_case_collector import HardCaseCollector
    from src.inference import InferenceEngine
    from src.logger import SecurityLogger
    from src.pipeline import Pipeline, PipelineComponents
    from src.preprocessor import Preprocessor

    components = PipelineComponents(
        camera=Camera(config.get("camera")),
        aligner=Aligner(config.get("alignment")),
        detector=FaceDetector(config.get("face_detection")),
        preprocessor=Preprocessor(config.get("preprocessing")),
        engine=InferenceEngine(config.get("inference")),
        decider=DecisionLogic(config.get("decision")),
        actuator=build_actuator(config.get("actuator")),
        logger=SecurityLogger(config.get("logging")),
        collector=HardCaseCollector(config.get("hard_case_collector")),
    )
    return Pipeline(components)


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.spoof_threshold is not None:
        config.setdefault("decision", {})["spoof_threshold"] = float(args.spoof_threshold)
    if args.threshold_floor is not None:
        config.setdefault("decision", {})["threshold_floor"] = float(args.threshold_floor)
    return config


def main() -> None:
    args = parse_args()
    config = load_pipeline_config(args.config.resolve())
    config = apply_cli_overrides(config, args)
    if args.frames_dir is not None:
        run_offline_frames_mode(
            config=config,
            frames_dir=args.frames_dir.resolve(),
            results_json_path=None if args.results_json is None else args.results_json.resolve(),
            sample_ids=None if args.sample_selector is None else [args.sample_selector],
        )
        return
    pipeline = build_pipeline(config)
    pipeline.run(max_frames=args.max_frames, print_every=args.print_every)


if __name__ == "__main__":
    main()
