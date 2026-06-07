from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort


@dataclass(slots=True)
class InferenceConfig:
    model_path: str = "models/rgb_depth_qfuse.onnx"
    num_threads: int = 8
    providers: tuple[str, ...] = ("CUDAExecutionProvider", "CPUExecutionProvider")

    @classmethod
    def from_mapping(cls, payload: dict[str, Any] | None) -> "InferenceConfig":
        payload = payload or {}
        providers = payload.get("providers", ["CUDAExecutionProvider", "CPUExecutionProvider"])
        return cls(
            model_path=str(payload.get("model_path", "models/rgb_depth_qfuse.onnx")),
            num_threads=int(payload.get("num_threads", 8)),
            providers=tuple(str(item) for item in providers),
        )


@dataclass(slots=True)
class InferenceResult:
    logits: np.ndarray
    probabilities: np.ndarray
    spoof_probability: float
    qdepth: float | None
    inference_ms: float


class InferenceEngine:
    def __init__(self, config: dict[str, Any] | InferenceConfig) -> None:
        self.config = config if isinstance(config, InferenceConfig) else InferenceConfig.from_mapping(config)
        model_path = Path(self.config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")

        available = set(ort.get_available_providers())
        selected = [provider for provider in self.config.providers if provider in available]
        if not selected:
            selected = ["CPUExecutionProvider"] if "CPUExecutionProvider" in available else list(available)
        if not selected:
            raise RuntimeError("No ONNX Runtime execution providers are available.")
        self.active_providers = tuple(selected)

        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = self.config.num_threads
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=list(self.active_providers),
        )
        self._input_names = [item.name for item in self._session.get_inputs()]
        self._output_names = [item.name for item in self._session.get_outputs()]

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def run(self, rgb_tensor: np.ndarray, depth_tensor: np.ndarray) -> InferenceResult:
        feed = {"rgb": rgb_tensor.astype(np.float32)}
        if "depth" in self._input_names:
            feed["depth"] = depth_tensor.astype(np.float32)

        start = time.perf_counter()
        outputs = self._session.run(self._output_names, feed)
        inference_ms = (time.perf_counter() - start) * 1000.0
        output_map = dict(zip(self._output_names, outputs))
        logits = np.asarray(output_map["logits"], dtype=np.float32)
        probabilities = self._softmax(logits)
        qdepth = None
        if "qdepth" in output_map:
            qdepth_array = np.asarray(output_map["qdepth"], dtype=np.float32).reshape(-1)
            qdepth = float(qdepth_array[0])
        return InferenceResult(
            logits=logits,
            probabilities=probabilities,
            spoof_probability=float(probabilities[0, 1]),
            qdepth=qdepth,
            inference_ms=inference_ms,
        )
