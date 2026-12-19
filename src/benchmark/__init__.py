"""Reproducible Harsh-Environment Degradation Benchmark Package for TUK-SMT-Multimodal-AI."""

from src.benchmark.degradation import (
    ALL_DEGRADATIONS,
    DEGRADATION_SEVERITY_PRESETS,
    IMAGE_DEGRADATIONS,
    SENSOR_DEGRADATIONS,
    VALID_OCCLUSION_FILLS,
    VALID_SEVERITIES,
    DegradationSpec,
    DegradedSMTTestDataset,
    apply_image_degradation,
    apply_sensor_degradation,
    build_benchmark_suite,
    degrade_image,
    degrade_sensor,
    derive_sample_seed,
    load_sealed_test_records,
)

__all__ = [
    "ALL_DEGRADATIONS",
    "DEGRADATION_SEVERITY_PRESETS",
    "IMAGE_DEGRADATIONS",
    "SENSOR_DEGRADATIONS",
    "VALID_OCCLUSION_FILLS",
    "VALID_SEVERITIES",
    "DegradationSpec",
    "DegradedSMTTestDataset",
    "apply_image_degradation",
    "apply_sensor_degradation",
    "build_benchmark_suite",
    "degrade_image",
    "degrade_sensor",
    "derive_sample_seed",
    "load_sealed_test_records",
]
