"""Visual (Grad-CAM) and Sensor (±sigma) Explainable AI Package for TUK-SMT-Multimodal-AI."""

from src.xai.gradcam import (
    MultimodalGradCAM,
    compute_activation_area_ratio,
    compute_sensor_deviations,
    denormalize_image_tensor,
    extract_sample_xai,
    render_gradcam_overlay,
    save_gradcam_overlay,
    save_xai_summary_json,
)

__all__ = [
    "MultimodalGradCAM",
    "compute_activation_area_ratio",
    "compute_sensor_deviations",
    "denormalize_image_tensor",
    "extract_sample_xai",
    "render_gradcam_overlay",
    "save_gradcam_overlay",
    "save_xai_summary_json",
]
