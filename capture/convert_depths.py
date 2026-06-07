from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from main import ROOT_DIR, colorize_depth_for_preview, depth_to_casia_grayscale


def _load_depth_source(depth_path: Path) -> np.ndarray:
    stem = depth_path.stem
    root = depth_path.parent
    raw_npy = root / f"{stem}_raw.npy"
    raw_png = root / f"{stem}_raw.png"

    if raw_npy.exists():
        depth = np.load(raw_npy)
        return np.ascontiguousarray(depth)
    if raw_png.exists():
        depth = cv2.imread(str(raw_png), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise FileNotFoundError(f"Unable to read raw depth file: {raw_png}")
        return np.ascontiguousarray(depth)

    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(f"Unable to read depth file: {depth_path}")
    if depth.ndim == 3:
        if depth.shape[2] == 4:
            depth = cv2.cvtColor(depth, cv2.COLOR_BGRA2GRAY)
        else:
            depth = cv2.cvtColor(depth, cv2.COLOR_BGR2GRAY)

    # Fallback path for older already-normalized grayscale depth files.
    # Nonzero brighter values are treated as nearer and remapped into the new CASIA-style range.
    gray = depth.astype(np.float32)
    valid = gray > 0
    reconstructed = np.zeros_like(gray, dtype=np.float32)
    if np.any(valid):
        valid_values = gray[valid]
        lower = float(np.percentile(valid_values, 2.0))
        upper = float(np.percentile(valid_values, 98.0))
        if upper > lower:
            scaled = np.clip((gray - lower) / (upper - lower), 0.0, 1.0)
        else:
            scaled = valid.astype(np.float32)
        reconstructed[valid] = 1.0 - scaled[valid]
    return np.ascontiguousarray((reconstructed * 1000.0).astype(np.uint16))


def convert_frames(frames_dir: Path) -> int:
    converted = 0
    for depth_path in sorted(frames_dir.glob("*_depth.png")):
        if depth_path.name.endswith("_depth_preview.png") or depth_path.name.endswith("_depth_raw.png"):
            continue
        depth_source = _load_depth_source(depth_path)
        casia_gray = depth_to_casia_grayscale(depth_source)
        preview = colorize_depth_for_preview(depth_source)
        preview_path = depth_path.with_name(f"{depth_path.stem}_preview.png")

        cv2.imwrite(str(depth_path), casia_gray)
        cv2.imwrite(str(preview_path), preview)
        print(f"converted: {depth_path}")
        print(f"updated preview: {preview_path}")
        converted += 1
    return converted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert captured depth images to CASIA-style grayscale with near=white, far=gray, background=black."
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=ROOT_DIR / "frames",
        help="Directory containing captured *_depth.png files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames_dir = args.frames_dir.resolve()
    converted = convert_frames(frames_dir)
    print(f"done: converted {converted} depth image(s) in {frames_dir}")


if __name__ == "__main__":
    main()
