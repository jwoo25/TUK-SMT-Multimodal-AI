"""SMT Multimodal Data Pipeline package (lazy exports for clean `python -m` CLI execution)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "SENSOR_FEATURES": "src.data.indexing",
    "DEFAULT_SENSOR_SEQ_LEN": "src.data.indexing",
    "EXPECTED_FULL_COUNTS": "src.data.indexing",
    "DataSplitBundle": "src.data.indexing",
    "normalize_sample_id": "src.data.indexing",
    "is_defect_category_name": "src.data.indexing",
    "is_defect_category": "src.data.indexing",
    "fit_sensor_scaler": "src.data.indexing",
    "save_scaler_stats": "src.data.indexing",
    "load_scaler_stats": "src.data.indexing",
    "verify_no_leakage": "src.data.indexing",
    "load_and_split_metadata": "src.data.indexing",
    "seed_everything": "src.data.indexing",
    "RandomRightAngleRotation": "src.data.augment",
    "SMTSensorAugment": "src.data.augment",
    "build_image_transform": "src.data.augment",
    "build_sensor_transform": "src.data.augment",
    "add_augmentation_args": "src.data.augment",
    "SMTMultimodalDataset": "src.data.dataset",
    "load_class_map": "src.data.dataset",
    "resolve_representative_category_id": "src.data.dataset",
    "create_dataloaders": "src.data.dataset",
    "add_task_args": "src.data.dataset",
    "inspect_class_distribution": "src.data.inspect_classes",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module = import_module(_EXPORTS[name])
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
