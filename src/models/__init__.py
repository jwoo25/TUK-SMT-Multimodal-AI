"""SMT Multimodal Model Architecture package (Vision/Sensor Encoders & Fusion modules)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "SUPPORTED_VISION_BACKBONES": "src.models.encoders",
    "SUPPORTED_SENSOR_BACKBONES": "src.models.encoders",
    "normalize_sensor_backbone_name": "src.models.encoders",
    "VisionEncoder": "src.models.encoders",
    "SensorEncoder": "src.models.encoders",
    "SUPPORTED_FUSION_MODES": "src.models.fusion",
    "ConfidenceGatedFusion": "src.models.fusion",
    "SMTMultimodalClassifier": "src.models.fusion",
    "SMTMultimodalModel": "src.models.fusion",
    "build_multimodal_model": "src.models.fusion",
    "unpack_model_output": "src.models.fusion",
    "count_parameters": "src.models.fusion",
    "count_parameters_millions": "src.models.fusion",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module = import_module(_EXPORTS[name])
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
