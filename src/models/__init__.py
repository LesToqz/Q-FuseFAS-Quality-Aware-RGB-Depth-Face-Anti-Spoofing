from __future__ import annotations

from src.models.rgb_depth_baseline_model import RGBDepthBaselineModel
from src.models.rgb_depth_qfuse_model import RGBDepthQFuseModel
from src.models.rgb_model import RGBOnlyModel

MODEL_TO_INPUT_MODE = {
    "rgb_only": "rgb",
    "rgb_depth_baseline": "rgbd",
    "rgb_depth_qfuse": "rgbd",
}


def create_model(
    model_type: str,
    *,
    pretrained: bool,
    dropout: float,
    hidden_dim: int,
    num_classes: int = 2,
):
    if model_type == "rgb_only":
        return RGBOnlyModel(
            pretrained=pretrained,
            dropout=dropout,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
        )
    if model_type == "rgb_depth_baseline":
        return RGBDepthBaselineModel(
            pretrained=pretrained,
            dropout=dropout,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
        )
    if model_type == "rgb_depth_qfuse":
        return RGBDepthQFuseModel(
            pretrained=pretrained,
            dropout=dropout,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
        )
    raise ValueError(f"Unsupported model type: {model_type}")


def model_input_mode(model_type: str) -> str:
    try:
        return MODEL_TO_INPUT_MODE[model_type]
    except KeyError as error:
        raise ValueError(f"Unsupported model type: {model_type}") from error

