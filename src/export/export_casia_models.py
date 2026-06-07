from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from src.config import PathConfig
from src.evaluation.common import _build_model_from_checkpoint, _load_checkpoint
from src.models import model_input_mode


class ExportWrapper(nn.Module):
    def __init__(self, model: nn.Module, model_type: str) -> None:
        super().__init__()
        self.model = model
        self.model_type = model_type

    def forward(
        self,
        rgb: torch.Tensor,
        depth: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.model_type == "rgb_only":
            outputs = self.model(rgb)
        else:
            if depth is None:
                raise ValueError("Depth input is required for RGB+Depth export.")
            outputs = self.model(rgb, depth)
        logits = outputs["logits"]
        if self.model_type == "rgb_depth_qfuse":
            return logits, outputs["qdepth"]
        return logits


def _export_output_names(model_type: str) -> list[str]:
    if model_type == "rgb_depth_qfuse":
        return ["logits", "qdepth"]
    return ["logits"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export CASIA-SURF models to ONNX.")
    default_project_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--project-root", type=Path, default=default_project_root)
    parser.add_argument("--checkpoints-dir", type=Path, default=None)
    parser.add_argument("--exports-dir", type=Path, default=None)
    parser.add_argument(
        "--model-type",
        choices=("rgb_only", "rgb_depth_baseline", "rgb_depth_qfuse"),
        default=None,
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def _default_checkpoint_path(paths: PathConfig, model_type: str) -> Path:
    return paths.checkpoints_dir / f"{model_type}_casia_surf" / "best.pt"


def _export_single_model(
    *,
    model_type: str,
    checkpoint_path: Path,
    output_path: Path,
    image_size: int,
    opset: int,
    verify: bool,
) -> None:
    checkpoint = _load_checkpoint(checkpoint_path, device=torch.device("cpu"))
    model = _build_model_from_checkpoint(model_type, checkpoint, device=torch.device("cpu"))
    wrapper = ExportWrapper(model, model_type=model_type).eval()

    dummy_rgb = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    input_names = ["rgb"]
    output_names = _export_output_names(model_type)
    dynamic_axes = {"rgb": {0: "batch"}, "logits": {0: "batch"}}
    if "qdepth" in output_names:
        dynamic_axes["qdepth"] = {0: "batch"}
    if model_input_mode(model_type) == "rgb":
        export_args = (dummy_rgb,)
    else:
        dummy_depth = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
        export_args = (dummy_rgb, dummy_depth)
        input_names.append("depth")
        dynamic_axes["depth"] = {0: "batch"}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        export_args,
        output_path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"exported: {output_path}")

    if verify:
        session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        inputs = {"rgb": dummy_rgb.numpy()}
        if model_input_mode(model_type) == "rgbd":
            inputs["depth"] = export_args[1].numpy()
        with torch.no_grad():
            pytorch_outputs = wrapper(*export_args)
        if not isinstance(pytorch_outputs, tuple):
            pytorch_outputs = (pytorch_outputs,)
        onnx_outputs = session.run(output_names, inputs)
        for name, pytorch_output, onnx_output in zip(output_names, pytorch_outputs, onnx_outputs):
            pytorch_array = pytorch_output.detach().numpy()
            if not np.allclose(pytorch_array, onnx_output, atol=1e-3, rtol=1e-3):
                raise RuntimeError(f"ONNX verification failed for {model_type} output '{name}'")
        print(f"verified: {output_path.name}")


def export_single_model(
    *,
    model_type: str,
    checkpoint_path: Path,
    output_path: Path,
    image_size: int = 160,
    opset: int = 17,
    verify: bool = True,
) -> None:
    _export_single_model(
        model_type=model_type,
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        image_size=image_size,
        opset=opset,
        verify=verify,
    )


def main() -> None:
    args = parse_args()
    paths = PathConfig(
        project_root=args.project_root,
        checkpoints_dir=args.checkpoints_dir,
        exports_dir=args.exports_dir,
    )
    targets = [args.model_type] if args.model_type else [
        "rgb_only",
        "rgb_depth_baseline",
        "rgb_depth_qfuse",
    ]

    for model_type in targets:
        checkpoint_path = args.checkpoint or _default_checkpoint_path(paths, model_type)
        if not checkpoint_path.exists():
            print(f"skip: checkpoint not found for {model_type} at {checkpoint_path}")
            continue
        output_path = paths.exports_dir / f"{model_type}.onnx"
        _export_single_model(
            model_type=model_type,
            checkpoint_path=checkpoint_path,
            output_path=output_path,
            image_size=args.image_size,
            opset=args.opset,
            verify=args.verify,
        )


if __name__ == "__main__":
    main()
