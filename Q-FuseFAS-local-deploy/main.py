from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _project_venv_python() -> Path:
    return _project_root() / ".venv" / "Scripts" / "python.exe"


def _running_in_project_venv() -> bool:
    return Path(sys.executable).resolve() == _project_venv_python().resolve()


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def _rerun_in_project_venv_if_available() -> None:
    venv_python = _project_venv_python()
    if not venv_python.exists() or _running_in_project_venv():
        return

    dependencies = ("numpy", "cv2", "onnxruntime")
    if all(_module_available(module_name) for module_name in dependencies):
        return

    completed = subprocess.run(
        [str(venv_python), Path(__file__).name, *sys.argv[1:]],
        cwd=str(Path(__file__).resolve().parent),
        check=False,
    )
    raise SystemExit(completed.returncode)


def _ensure_required_modules() -> None:
    required = {
        "numpy": "pip install -r requirements.txt",
        "cv2": "pip install -r requirements.txt",
        "onnxruntime": "pip install -r requirements.txt",
        "pyrealsense2": "pip install -r requirements.txt",
    }
    missing = [name for name in required if not _module_available(name)]
    if not missing:
        return

    hints = []
    if _project_venv_python().exists():
        hints.append(r"..\.venv\Scripts\python -m pip install -r requirements.txt")
        hints.append(r"..\.venv\Scripts\python main.py --max-frames 100")
    else:
        hints.append("pip install -r requirements.txt")
        hints.append("python main.py --max-frames 100")

    missing_text = ", ".join(missing)
    hint_text = "\n".join(hints)
    raise RuntimeError(
        "Missing required Python modules for Q-FuseFAS local deployment: "
        f"{missing_text}\nInstall with one of:\n{hint_text}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Q-FuseFAS local Windows validation pipeline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "config" / "pipeline_config.json",
        help="Path to the local deployment pipeline config JSON.",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit for test runs.")
    parser.add_argument(
        "--print-every",
        type=int,
        default=30,
        help="Print a short runtime summary every N processed frames.",
    )
    parser.add_argument("--no-preview", action="store_true", help="Disable the OpenCV preview window.")
    parser.add_argument(
        "--record",
        action="store_true",
        help="Save every frame pair to recordings/ from the start of the session.",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Force CPU inference even if CUDAExecutionProvider is available.",
    )
    parser.add_argument(
        "--frame-interval",
        type=float,
        default=0.0,
        help="Minimum seconds between processed frames. 0 = process as fast as possible.",
    )
    parser.add_argument(
        "--record-slow",
        action="store_true",
        help="Diagnostic mode: record 10 frames at 1 FPS with high accuracy depth. "
        "Equivalent to --max-frames 10 --frame-interval 1.0 --record --print-every 1.",
    )
    parser.add_argument(
        "--spoof-threshold",
        type=float,
        default=None,
        help="Optional local override for the spoof decision threshold.",
    )
    return parser.parse_args()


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
    _resolve("visualizer", "recordings_dir")
    payload["_deployment_root"] = str(deployment_root)
    return payload


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    # --record-slow shortcut: 10 frames, 1 FPS, recording on, verbose
    if args.record_slow:
        args.max_frames = 10
        args.frame_interval = 1.0
        args.record = True
        args.print_every = 1
        config.setdefault("camera", {})["use_high_accuracy_preset"] = True
        config.setdefault("camera", {})["laser_power"] = 240
        config.setdefault("camera", {})["emitter_enabled"] = True
        config.setdefault("alignment", {})["enable_spatial_filter"] = False
        config.setdefault("alignment", {})["enable_temporal_filter"] = False
        config.setdefault("alignment", {})["enable_hole_filling_filter"] = False

    if args.no_preview:
        config.setdefault("visualizer", {})["enabled"] = False
    if args.record:
        config.setdefault("visualizer", {})["record_on_startup"] = True
    if args.cpu_only:
        config.setdefault("inference", {})["providers"] = ["CPUExecutionProvider"]
    if args.spoof_threshold is not None:
        config.setdefault("decision", {})["spoof_threshold"] = float(args.spoof_threshold)
    return config


def build_pipeline(config: dict[str, Any]):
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
    from src.visualizer import Visualizer

    components = PipelineComponents(
        camera=Camera(config.get("camera")),
        aligner=Aligner(config.get("alignment")),
        detector=FaceDetector(config.get("face_detection")),
        preprocessor=Preprocessor(config.get("preprocessing")),
        engine=InferenceEngine(config.get("inference")),
        decider=DecisionLogic(config.get("decision")),
        actuator=build_actuator(config.get("actuator")),
        visualizer=Visualizer(config.get("visualizer")),
        logger=SecurityLogger(config.get("logging")),
        collector=HardCaseCollector(config.get("hard_case_collector")),
    )
    return Pipeline(components)


def main() -> None:
    _rerun_in_project_venv_if_available()
    _ensure_required_modules()
    args = parse_args()
    config = load_pipeline_config(args.config.resolve())
    config = apply_cli_overrides(config, args)
    pipeline = build_pipeline(config)
    pipeline.run(
        max_frames=args.max_frames,
        print_every=args.print_every,
        frame_interval=args.frame_interval,
    )


if __name__ == "__main__":
    main()
