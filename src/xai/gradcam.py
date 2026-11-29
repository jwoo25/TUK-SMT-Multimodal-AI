"""Visual (Grad-CAM) & Time-Series Sensor (±σ) Explainable AI Module for SMT Defect Diagnosis.

Provides multimodal evidence extraction for both paper qualitative figures and Phase 4
RAG-assisted root-cause diagnosis:

1. **Visual Evidence (Grad-CAM via ``VisionEncoder.get_target_layer()``)**:
   - Hooks the final convolutional/feature stage returned by ``VisionEncoder.get_target_layer()``
     across all supported backbones (``resnet50``, ``efficientnet_b0``, ``convnext_tiny``,
     ``mobilenet_v3_small``) without triggering inplace-ReLU backward-hook errors.
   - Produces a normalized ``[0, 1]`` spatial heatmap, blends and saves an RGB overlay PNG
     on top of the original PCB image, and computes the **relative activation area ratio**
     (fraction of pixels above ``activation_threshold``, default ``0.5``).
2. **Sensor Evidence (Train-Distribution ±σ Deviation Analysis)**:
   - Loads Train-only ``scaler_stats.json`` for the 5 SMT equipment sensors
     (``temperature``, ``humidity``, ``vibration``, ``acceleration``, ``noise``).
   - Computes per-timestep and peak signed z-scores (``±σ`` relative to Train mean/std),
     flags anomalous sensors exceeding ``anomaly_sigma_threshold``, and exports a clean
     JSON summary ready for downstream RAG manual retrieval and dashboards.

CLI Usage
---------
Offline dry-run verification (synthetic PCB image + dummy gated model)::

    python -m src.xai.gradcam --dry_run --output_dir outputs/xai_dryrun

Run on a trained checkpoint and real PCB image + JSON pair::

    python -m src.xai.gradcam \\
        --checkpoint outputs/exp_gated/best_model.pt \\
        --scaler_stats outputs/exp_gated/scaler_stats.json \\
        --image path/to/pcb.jpg \\
        --json_path path/to/pcb.json \\
        --output_dir outputs/xai_samples
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.data.augment import DEFAULT_IMAGENET_MEAN, DEFAULT_IMAGENET_STD
from src.data.indexing import (
    DEFAULT_SENSOR_SEQ_LEN,
    SENSOR_FEATURES,
    load_scaler_stats,
    seed_everything,
)
from src.models.encoders import VisionEncoder
from src.models.fusion import build_multimodal_model, unpack_model_output


# =====================================================================
# Image Un-normalization & Heatmap Overlay Utilities
# =====================================================================
def denormalize_image_tensor(
    img_tensor: torch.Tensor,
    mean: Sequence[float] = DEFAULT_IMAGENET_MEAN,
    std: Sequence[float] = DEFAULT_IMAGENET_STD,
) -> np.ndarray:
    """Convert a normalized ``(3, H, W)`` or ``(1, 3, H, W)`` tensor back to RGB ``uint8`` ``(H, W, 3)``."""
    t = img_tensor.detach().float().cpu()
    if t.ndim == 4:
        t = t[0]
    if t.ndim != 3 or t.shape[0] != 3:
        raise ValueError(f"Expected (3, H, W) image tensor, got shape {tuple(t.shape)}")
    mean_t = torch.tensor(list(mean), dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(list(std), dtype=torch.float32).view(3, 1, 1)
    img_01 = (t * std_t + mean_t).clamp(0.0, 1.0)
    rgb = (img_01.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return rgb


def compute_activation_area_ratio(
    heatmap: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute relative spatial area of Grad-CAM activations above ``threshold`` in ``[0, 1]``.

    Args:
        heatmap: Normalized 2D Grad-CAM array of shape ``(H, W)`` with values in ``[0, 1]``.
        threshold: Relative activation cutoff (default ``0.5``, i.e. top 50% intensity).

    Returns:
        Dictionary containing ``activation_threshold``, ``activation_area_ratio`` (0~1),
        ``activation_area_percent`` (0~100), ``active_pixels``, ``total_pixels``,
        ``cam_mean``, ``cam_max``, ``peak_xy_norm``, and ``active_bbox_norm``.
    """
    if not (0.0 <= float(threshold) <= 1.0):
        raise ValueError(f"threshold는 [0.0, 1.0] 범위여야 합니다. 받은 값: {threshold}")

    cam = np.asarray(heatmap, dtype=np.float32)
    if cam.ndim != 2 or cam.size == 0:
        raise ValueError(f"heatmap은 비어 있지 않은 2D (H, W) 배열이어야 합니다. 받은 shape: {cam.shape}")

    h, w = cam.shape
    active_mask = cam >= float(threshold)
    active_pixels = int(active_mask.sum())
    total_pixels = int(h * w)
    area_ratio = float(active_pixels / total_pixels)

    peak_flat = int(np.argmax(cam))
    peak_y, peak_x = divmod(peak_flat, w)
    peak_xy_norm = [
        round(float(peak_x) / max(w - 1, 1), 4),
        round(float(peak_y) / max(h - 1, 1), 4),
    ]

    if active_pixels > 0:
        ys, xs = np.nonzero(active_mask)
        active_bbox_norm: Optional[List[float]] = [
            round(float(xs.min()) / max(w - 1, 1), 4),
            round(float(ys.min()) / max(h - 1, 1), 4),
            round(float(xs.max()) / max(w - 1, 1), 4),
            round(float(ys.max()) / max(h - 1, 1), 4),
        ]
    else:
        active_bbox_norm = None

    return {
        "activation_threshold": float(threshold),
        "activation_area_ratio": round(area_ratio, 6),
        "activation_area_percent": round(area_ratio * 100.0, 4),
        "active_pixels": active_pixels,
        "total_pixels": total_pixels,
        "cam_mean": round(float(cam.mean()), 6),
        "cam_max": round(float(cam.max()), 6),
        "peak_xy_norm": peak_xy_norm,
        "active_bbox_norm": active_bbox_norm,
    }


def _get_colormap(name: str) -> Any:
    if hasattr(matplotlib, "colormaps"):
        return matplotlib.colormaps.get_cmap(name)
    return plt.get_cmap(name)


def render_gradcam_overlay(
    image: Union[Image.Image, np.ndarray, torch.Tensor],
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: str = "jet",
    imagenet_mean: Sequence[float] = DEFAULT_IMAGENET_MEAN,
    imagenet_std: Sequence[float] = DEFAULT_IMAGENET_STD,
) -> Image.Image:
    """Blend a normalized ``[0, 1]`` Grad-CAM heatmap over the original RGB PCB image.

    Args:
        image: Original RGB image as ``PIL.Image``, ``(H, W, 3)`` uint8 ``np.ndarray``,
            or ImageNet-normalized ``(3, H, W)`` / ``(1, 3, H, W)`` ``torch.Tensor``.
        heatmap: 2D float array ``(H_cam, W_cam)`` in ``[0, 1]``. Automatically resized
            to match ``image`` spatial dimensions if needed.
        alpha: Overlay opacity for the heatmap in ``[0, 1]`` (default ``0.45``).
        colormap: Matplotlib colormap name (default ``"jet"``).

    Returns:
        Blended RGB ``PIL.Image``.
    """
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha는 [0.0, 1.0] 범위여야 합니다. 받은 값: {alpha}")

    if isinstance(image, torch.Tensor):
        orig_rgb = denormalize_image_tensor(image, mean=imagenet_mean, std=imagenet_std)
    elif isinstance(image, Image.Image):
        orig_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        arr = np.asarray(image)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"이미지 배열은 (H, W, 3) RGB여야 합니다. 받은 shape: {arr.shape}")
        if arr.dtype != np.uint8:
            scale = 255.0 if arr.max() <= 1.0 else 1.0
            orig_rgb = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
        else:
            orig_rgb = arr

    h, w = orig_rgb.shape[:2]
    cam = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
    if cam.shape != (h, w):
        cam_img = Image.fromarray((cam * 255.0).round().astype(np.uint8), mode="L")
        cam_resized = cam_img.resize((w, h), resample=Image.Resampling.BILINEAR)
        cam = np.asarray(cam_resized, dtype=np.float32) / 255.0

    cmap = _get_colormap(colormap)
    heat_rgb = (cmap(cam)[..., :3] * 255.0).round().astype(np.float32)
    blended = (1.0 - float(alpha)) * orig_rgb.astype(np.float32) + float(alpha) * heat_rgb
    blended_u8 = np.clip(blended, 0.0, 255.0).round().astype(np.uint8)
    return Image.fromarray(blended_u8, mode="RGB")


def save_gradcam_overlay(
    image: Union[Image.Image, np.ndarray, torch.Tensor],
    heatmap: np.ndarray,
    save_path: Union[str, Path],
    alpha: float = 0.45,
    colormap: str = "jet",
) -> Path:
    """Render and save the Grad-CAM RGB overlay PNG to ``save_path``."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    overlay = render_gradcam_overlay(
        image=image,
        heatmap=heatmap,
        alpha=alpha,
        colormap=colormap,
    )
    overlay.save(out_path, format="PNG")
    return out_path


# =====================================================================
# Multimodal Grad-CAM Extractor (VisionEncoder.get_target_layer())
# =====================================================================
class MultimodalGradCAM:
    """Grad-CAM extractor wired directly to ``VisionEncoder.get_target_layer()``.

    Works seamlessly with ``SMTMultimodalClassifier`` (``vision_only``, ``concat``,
    ``gated``) as well as any model exposing ``.vision_encoder.get_target_layer()``.
    Uses a forward hook paired with an output-tensor gradient hook (``tensor.register_hook``)
    to avoid inplace-ReLU backward-hook conflicts in ResNet50 / EfficientNet / MobileNetV3.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None,
    ) -> None:
        self.model = model
        self.target_layer = target_layer if target_layer is not None else self._resolve_target_layer(model)
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._fwd_handle: Optional[Any] = None

    @staticmethod
    def _resolve_target_layer(model: nn.Module) -> nn.Module:
        if isinstance(model, VisionEncoder):
            return model.get_target_layer()
        vision_encoder = getattr(model, "vision_encoder", None)
        if vision_encoder is None or not hasattr(vision_encoder, "get_target_layer"):
            raise ValueError(
                "Grad-CAM은 VisionEncoder를 포함한 모델(vision_only / concat / gated)에서만 "
                "사용할 수 있습니다 (sensor_only 모델에는 vision_encoder가 없습니다)."
            )
        return vision_encoder.get_target_layer()

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad.detach()

    def _forward_hook(self, _module: nn.Module, _inputs: Tuple[Any, ...], output: Any) -> None:
        feat = output[0] if isinstance(output, tuple) else output
        if not isinstance(feat, torch.Tensor):
            raise TypeError(f"Target layer output must be a Tensor, got {type(feat)}")
        self._activations = feat.detach()
        if feat.requires_grad:
            feat.register_hook(self._save_gradient)

    def _attach(self) -> None:
        self.remove_hooks()
        self._activations = None
        self._gradients = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._forward_hook)

    def remove_hooks(self) -> None:
        """Remove registered PyTorch hooks cleanly to prevent memory leaks."""
        if self._fwd_handle is not None:
            self._fwd_handle.remove()
            self._fwd_handle = None

    def __enter__(self) -> "MultimodalGradCAM":
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.remove_hooks()

    def generate(
        self,
        img_tensor: torch.Tensor,
        sensor_tensor: Optional[torch.Tensor] = None,
        target_class: Optional[int] = None,
        activation_threshold: float = 0.5,
        output_size: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        """Compute Grad-CAM heatmap, prediction probabilities, gates, and activation area ratio.

        Args:
            img_tensor: Input image tensor of shape ``(1, 3, H, W)`` or ``(3, H, W)``.
            sensor_tensor: Optional sensor tensor ``(1, 5, T)`` or ``(5, T)`` (required for
                ``concat`` and ``gated`` models).
            target_class: Target class index for backpropagation. If ``None``, defaults to
                the predicted argmax class.
            activation_threshold: Relative intensity threshold in ``[0, 1]`` for activation
                area ratio calculation (default ``0.5``).
            output_size: Optional ``(H, W)`` target heatmap resolution (defaults to input image H, W).

        Returns:
            Dictionary with keys: ``heatmap`` (2D float32 numpy array in ``[0, 1]``),
            ``pred_class``, ``target_class``, ``probs``, ``gates``, and ``activation_stats``.
        """
        if img_tensor.ndim == 3:
            img_in = img_tensor.unsqueeze(0)
        elif img_tensor.ndim == 4 and img_tensor.shape[0] == 1:
            img_in = img_tensor
        else:
            raise ValueError(
                f"Grad-CAM은 단일 샘플 (3, H, W) 또는 (1, 3, H, W)을 입력받습니다. "
                f"받은 shape: {tuple(img_tensor.shape)}"
            )

        sensor_in: Optional[torch.Tensor] = None
        if sensor_tensor is not None:
            if sensor_tensor.ndim == 2:
                sensor_in = sensor_tensor.unsqueeze(0)
            elif sensor_tensor.ndim == 3 and sensor_tensor.shape[0] == 1:
                sensor_in = sensor_tensor
            else:
                raise ValueError(
                    f"sensor_tensor는 (5, T) 또는 (1, 5, T)여야 합니다. "
                    f"받은 shape: {tuple(sensor_tensor.shape)}"
                )

        device = next(self.model.parameters()).device
        img_in = img_in.to(device=device, dtype=torch.float32).detach().requires_grad_(True)
        if sensor_in is not None:
            sensor_in = sensor_in.to(device=device, dtype=torch.float32).detach()

        was_training = self.model.training
        self.model.eval()
        self._attach()

        try:
            with torch.enable_grad():
                self.model.zero_grad(set_to_none=True)
                if isinstance(self.model, VisionEncoder):
                    logits = self.model(img_in)
                    gates = None
                else:
                    fusion_mode = getattr(self.model, "fusion_mode", "gated")
                    if fusion_mode == "vision_only":
                        raw_out = self.model(img=img_in)
                    else:
                        if sensor_in is None:
                            raise ValueError(
                                f"fusion_mode='{fusion_mode}' 모델의 Grad-CAM 계산에는 "
                                "sensor_tensor가 필요합니다."
                            )
                        raw_out = self.model(img=img_in, sensor=sensor_in)
                    logits, gates = unpack_model_output(raw_out)

                if logits.ndim != 2 or logits.shape[0] != 1:
                    raise ValueError(f"Expected logits shape (1, C), got {tuple(logits.shape)}")

                num_classes = int(logits.shape[1])
                probs_t = torch.softmax(logits.detach().float(), dim=-1)[0]
                pred_class = int(torch.argmax(probs_t).item())

                resolved_target = pred_class if target_class is None else int(target_class)
                if not (0 <= resolved_target < num_classes):
                    raise ValueError(
                        f"target_class={resolved_target}가 num_classes={num_classes} 범위를 벗어났습니다."
                    )

                score = logits[0, resolved_target]
                score.backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError(
                    "Grad-CAM hook이 활성화 또는 그래디언트를 캡처하지 못했습니다. "
                    "target_layer가 forward 그래프에 포함되어 있는지 확인하세요."
                )

            act = self._activations.float()
            grad = self._gradients.float()
            if act.ndim != 4 or grad.ndim != 4:
                raise ValueError(
                    f"Target layer feature map은 4D 텐서여야 합니다. "
                    f"받은 shape: act={tuple(act.shape)}, grad={tuple(grad.shape)}"
                )

            # Standard Grad-CAM spatial pooling over (H_f, W_f)
            weights = grad.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
            cam = (weights * act).sum(dim=1, keepdim=True)  # (1, 1, H_f, W_f)
            cam = F.relu(cam)

            target_hw = output_size if output_size is not None else (int(img_in.shape[2]), int(img_in.shape[3]))
            cam_up = F.interpolate(
                cam,
                size=target_hw,
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            cam_np = cam_up.detach().cpu().numpy().astype(np.float32)

            cam_min = float(cam_np.min())
            cam_max = float(cam_np.max())
            if cam_max - cam_min > 1e-8:
                cam_norm = (cam_np - cam_min) / (cam_max - cam_min)
            else:
                cam_norm = np.zeros_like(cam_np, dtype=np.float32)

            activation_stats = compute_activation_area_ratio(
                heatmap=cam_norm,
                threshold=activation_threshold,
            )

            gate_summary: Optional[Dict[str, float]] = None
            if gates is not None and "g_v" in gates and "g_s" in gates:
                gate_summary = {
                    "g_v": round(float(gates["g_v"].detach().float().cpu().reshape(-1)[0].item()), 6),
                    "g_s": round(float(gates["g_s"].detach().float().cpu().reshape(-1)[0].item()), 6),
                }

            return {
                "heatmap": cam_norm,
                "pred_class": pred_class,
                "target_class": resolved_target,
                "probs": [round(float(p), 6) for p in probs_t.cpu().tolist()],
                "gates": gate_summary,
                "activation_stats": activation_stats,
            }
        finally:
            self.remove_hooks()
            self.model.zero_grad(set_to_none=True)
            if was_training:
                self.model.train()


# =====================================================================
# Sensor ±σ Deviation Analysis (Train-Only scaler_stats.json)
# =====================================================================
def _resolve_scaler_payload(
    scaler_stats: Union[str, Path, Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]:
    """Load sensor mean, std, and feature names from a ``scaler_stats.json`` path or dict."""
    if isinstance(scaler_stats, (str, Path)):
        mean, std, payload = load_scaler_stats(scaler_stats)
        features = tuple(payload.get("features", SENSOR_FEATURES))
    elif isinstance(scaler_stats, dict):
        mean = np.asarray(scaler_stats["mean"], dtype=np.float32)
        std = np.asarray(scaler_stats["std"], dtype=np.float32)
        features = tuple(scaler_stats.get("features", SENSOR_FEATURES))
    else:
        raise TypeError(
            f"scaler_stats는 파일 경로 또는 dict여야 합니다. 받은 타입: {type(scaler_stats)}"
        )

    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
    if len(mean) != len(features) or len(std) != len(features):
        raise ValueError(
            f"scaler_stats 길이 불일치: features={len(features)}, mean={len(mean)}, std={len(std)}"
        )
    return mean, std, features


def compute_sensor_deviations(
    sensor_values: Union[np.ndarray, torch.Tensor],
    scaler_stats: Union[str, Path, Dict[str, Any]],
    is_standardized: bool = False,
    anomaly_sigma_threshold: float = 2.0,
) -> Dict[str, Any]:
    """Calculate ±σ deviations of the 5 SMT sensors relative to Train distribution statistics.

    Args:
        sensor_values: Sensor sequence of shape ``(5, T)`` or ``(1, 5, T)``.
        scaler_stats: Path to Train-only ``scaler_stats.json`` or parsed scaler dictionary.
        is_standardized: Set ``True`` if ``sensor_values`` are already z-scored using the
            Train ``StandardScaler``; set ``False`` for raw physical sensor measurements.
        anomaly_sigma_threshold: Absolute ``|σ|`` threshold to flag an anomalous sensor
            (default ``2.0``, i.e. outside ±2σ of Train distribution).

    Returns:
        JSON-serializable summary dictionary containing per-sensor ``±σ`` statistics and
        top-level anomaly highlights.
    """
    mean, std, features = _resolve_scaler_payload(scaler_stats)

    if isinstance(sensor_values, torch.Tensor):
        arr = sensor_values.detach().float().cpu().numpy()
    else:
        arr = np.asarray(sensor_values, dtype=np.float32)

    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] != len(features):
        raise ValueError(
            f"sensor_values는 ({len(features)}, T) shape이어야 합니다. 받은 shape: {arr.shape}"
        )

    if is_standardized:
        z_arr = arr.astype(np.float32)
        raw_arr = z_arr * std[:, None] + mean[:, None]
    else:
        raw_arr = arr.astype(np.float32)
        z_arr = (raw_arr - mean[:, None]) / std[:, None]

    per_sensor: Dict[str, Dict[str, Any]] = {}
    anomalous_sensors: List[str] = []
    most_deviated_sensor = features[0]
    max_abs_sigma = -1.0

    for idx, feat in enumerate(features):
        raw_ch = raw_arr[idx]
        z_ch = z_arr[idx]
        abs_z = np.abs(z_ch)
        peak_t = int(np.argmax(abs_z))
        z_peak_signed = float(z_ch[peak_t])
        z_abs_max = float(abs_z[peak_t])
        z_mean = float(z_ch.mean())
        is_anom = bool(z_abs_max >= float(anomaly_sigma_threshold))

        if z_peak_signed >= float(anomaly_sigma_threshold):
            direction = "high"
        elif z_peak_signed <= -float(anomaly_sigma_threshold):
            direction = "low"
        else:
            direction = "normal"

        if is_anom:
            anomalous_sensors.append(feat)
        if z_abs_max > max_abs_sigma:
            max_abs_sigma = z_abs_max
            most_deviated_sensor = feat

        per_sensor[feat] = {
            "train_mean": round(float(mean[idx]), 6),
            "train_std": round(float(std[idx]), 6),
            "sample_mean": round(float(raw_ch.mean()), 6),
            "sample_min": round(float(raw_ch.min()), 6),
            "sample_max": round(float(raw_ch.max()), 6),
            "z_mean": round(z_mean, 4),
            "z_abs_max": round(z_abs_max, 4),
            "z_peak_signed": round(z_peak_signed, 4),
            "z_peak_timestep": peak_t,
            "z_series": [round(float(v), 4) for v in z_ch.tolist()],
            "direction": direction,
            "is_anomalous": is_anom,
            "formatted_sigma": f"{z_peak_signed:+.2f}σ",
        }

    return {
        "features": list(features),
        "seq_len": int(arr.shape[1]),
        "anomaly_sigma_threshold": float(anomaly_sigma_threshold),
        "most_deviated_sensor": most_deviated_sensor,
        "max_abs_sigma": round(float(max_abs_sigma), 4),
        "anomalous_sensors": anomalous_sensors,
        "sensors": per_sensor,
    }


def save_xai_summary_json(summary: Dict[str, Any], save_path: Union[str, Path]) -> Path:
    """Write a JSON-serializable XAI summary dictionary to disk."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return out_path


# =====================================================================
# End-to-End Multimodal XAI Extraction Helper
# =====================================================================
def extract_sample_xai(
    model: nn.Module,
    img_tensor: torch.Tensor,
    sensor_values: Union[np.ndarray, torch.Tensor],
    scaler_stats: Union[str, Path, Dict[str, Any]],
    output_dir: Union[str, Path],
    sample_id: str = "sample",
    original_image: Optional[Union[Image.Image, np.ndarray]] = None,
    sensor_is_standardized: bool = False,
    target_class: Optional[int] = None,
    activation_threshold: float = 0.5,
    anomaly_sigma_threshold: float = 2.0,
    alpha: float = 0.45,
    colormap: str = "jet",
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run combined Grad-CAM visual attribution and 5-sensor ±σ analysis for a single sample.

    Saves:
        - ``<output_dir>/<sample_id>_gradcam_overlay.png``
        - ``<output_dir>/<sample_id>_xai_summary.json``
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sensor ±σ deviation report based on Train-only scaler_stats.json
    sensor_report = compute_sensor_deviations(
        sensor_values=sensor_values,
        scaler_stats=scaler_stats,
        is_standardized=sensor_is_standardized,
        anomaly_sigma_threshold=anomaly_sigma_threshold,
    )

    # Prepare standardized sensor tensor for model forward pass
    mean, std, _ = _resolve_scaler_payload(scaler_stats)
    s_np = (
        sensor_values.detach().float().cpu().numpy()
        if isinstance(sensor_values, torch.Tensor)
        else np.asarray(sensor_values, dtype=np.float32)
    )
    if s_np.ndim == 3 and s_np.shape[0] == 1:
        s_np = s_np[0]
    s_norm = s_np if sensor_is_standardized else (s_np - mean[:, None]) / std[:, None]
    sensor_tensor = torch.from_numpy(np.ascontiguousarray(s_norm, dtype=np.float32)).unsqueeze(0)

    # 2. Visual Grad-CAM via VisionEncoder.get_target_layer()
    with MultimodalGradCAM(model) as cam_extractor:
        cam_res = cam_extractor.generate(
            img_tensor=img_tensor,
            sensor_tensor=sensor_tensor,
            target_class=target_class,
            activation_threshold=activation_threshold,
        )

    overlay_source: Union[Image.Image, np.ndarray, torch.Tensor] = (
        original_image if original_image is not None else img_tensor
    )
    overlay_path = save_gradcam_overlay(
        image=overlay_source,
        heatmap=cam_res["heatmap"],
        save_path=out_dir / f"{sample_id}_gradcam_overlay.png",
        alpha=alpha,
        colormap=colormap,
    )

    pred_idx = int(cam_res["pred_class"])
    target_idx = int(cam_res["target_class"])
    pred_name = (
        str(class_names[pred_idx])
        if (class_names is not None and pred_idx < len(class_names))
        else f"class_{pred_idx}"
    )
    target_name = (
        str(class_names[target_idx])
        if (class_names is not None and target_idx < len(class_names))
        else f"class_{target_idx}"
    )

    summary: Dict[str, Any] = {
        "sample_id": str(sample_id),
        "prediction": {
            "pred_class": pred_idx,
            "pred_label": pred_name,
            "target_class": target_idx,
            "target_label": target_name,
            "probs": cam_res["probs"],
            "confidence": round(float(cam_res["probs"][pred_idx]), 6),
        },
        "gates": cam_res["gates"],
        "visual_xai": {
            "overlay_path": str(overlay_path),
            **cam_res["activation_stats"],
        },
        "sensor_xai": sensor_report,
    }
    summary_path = save_xai_summary_json(
        summary=summary,
        save_path=out_dir / f"{sample_id}_xai_summary.json",
    )
    summary["summary_json_path"] = str(summary_path)
    return summary


# =====================================================================
# Standalone CLI Interface
# =====================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SMT Multimodal XAI Evidence Extractor (Grad-CAM + 5-Sensor ±σ Deviation)"
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="학습된 best_model.pt 경로")
    parser.add_argument("--scaler_stats", type=str, default=None, help="Train 전용 scaler_stats.json 경로")
    parser.add_argument("--image", type=str, default=None, help="분석할 PCB 이미지 경로")
    parser.add_argument("--json_path", type=str, default=None, help="분석할 센서 JSON 경로")
    parser.add_argument("--sample_id", type=str, default=None, help="저장 파일명에 사용할 샘플 ID")
    parser.add_argument("--target_class", type=int, default=None, help="Grad-CAM 타깃 클래스 인덱스")
    parser.add_argument(
        "--activation_threshold",
        type=float,
        default=0.5,
        help="Grad-CAM 활성화 영역 상대 면적 계산 임계치 (0~1, 기본: 0.5)",
    )
    parser.add_argument(
        "--anomaly_sigma_threshold",
        type=float,
        default=2.0,
        help="센서 이상 판정 ±σ 임계치 (기본: 2.0)",
    )
    parser.add_argument("--alpha", type=float, default=0.45, help="히트맵 오버레이 투명도 (기본: 0.45)")
    parser.add_argument("--image_size", type=int, default=224, help="모델 입력 해상도 (기본: 224)")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/xai",
        help="오버레이 PNG 및 JSON 요약 저장 경로",
    )
    parser.add_argument("--seed", type=int, default=42, help="난수 시드 (기본: 42)")
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="합성 이미지·센서 및 더미 모델로 Grad-CAM과 ±σ JSON 생성 검증",
    )
    return parser


def _parse_sensor_from_json(
    json_path: Union[str, Path],
    sensor_features: Sequence[str] = SENSOR_FEATURES,
    seq_len: int = DEFAULT_SENSOR_SEQ_LEN,
) -> np.ndarray:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    arr = np.zeros((len(sensor_features), seq_len), dtype=np.float32)
    s_list = data.get("sensor_data", [])
    if isinstance(s_list, list) and s_list:
        seq = s_list[0].get("sensor_sequence", [])
        for t in range(min(len(seq), seq_len)):
            step = seq[t]
            if isinstance(step, dict):
                for c_idx, feat in enumerate(sensor_features):
                    val = step.get(feat, 0.0)
                    arr[c_idx, t] = float(val) if val is not None else 0.0
    return arr


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    seed_everything(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_tf = transforms.Compose(
        [
            transforms.Resize((int(args.image_size), int(args.image_size))),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(DEFAULT_IMAGENET_MEAN), std=list(DEFAULT_IMAGENET_STD)),
        ]
    )

    if args.dry_run and not args.checkpoint:
        model = build_multimodal_model(
            vision_backbone="mobilenet_v3_small",
            sensor_backbone="1d_cnn",
            fusion_mode="gated",
            num_classes=2,
            pretrained=False,
        ).to(device)
        class_names = ["Normal (0)", "Defect (1)"]
        rng = np.random.default_rng(int(args.seed))
        raw_pil = Image.fromarray(
            rng.integers(20, 235, size=(int(args.image_size), int(args.image_size), 3), dtype=np.uint8),
            mode="RGB",
        )
        img_tensor = img_tf(raw_pil)
        scaler_dict = {
            "fit_split": "train_only",
            "features": list(SENSOR_FEATURES),
            "mean": [24.5, 52.0, 0.30, 0.020, 68.0],
            "std": [0.8, 1.0, 0.02, 0.003, 0.7],
        }
        # Inject an anomalous vibration spike (+3.0σ) for realistic dry-run demonstration
        sensor_raw = np.array(
            [
                [24.6, 24.7, 24.5, 24.8, 24.9],
                [52.1, 51.9, 52.0, 52.2, 52.0],
                [0.31, 0.32, 0.36, 0.35, 0.33],
                [0.021, 0.020, 0.022, 0.021, 0.020],
                [68.2, 68.1, 69.5, 69.0, 68.4],
            ],
            dtype=np.float32,
        )
        summary = extract_sample_xai(
            model=model,
            img_tensor=img_tensor,
            sensor_values=sensor_raw,
            scaler_stats=scaler_dict,
            output_dir=out_dir,
            sample_id=args.sample_id or "dryrun_sample",
            original_image=raw_pil,
            sensor_is_standardized=False,
            target_class=args.target_class,
            activation_threshold=float(args.activation_threshold),
            anomaly_sigma_threshold=float(args.anomaly_sigma_threshold),
            alpha=float(args.alpha),
            class_names=class_names,
        )
        print(
            f"[XAI DRY-RUN] overlay={summary['visual_xai']['overlay_path']} | "
            f"area_ratio={summary['visual_xai']['activation_area_ratio']:.4f} | "
            f"most_deviated={summary['sensor_xai']['most_deviated_sensor']} "
            f"({summary['sensor_xai']['max_abs_sigma']:.2f}σ)"
        )
        return summary

    if not args.checkpoint or not args.image or not args.json_path:
        raise ValueError(
            "--dry_run 모드가 아닐 때는 --checkpoint, --image, --json_path를 모두 지정해야 합니다."
        )

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_cfg = ckpt.get("config", {})
    model_cfg = ckpt_cfg.get("model", {})
    model = build_multimodal_model(
        vision_backbone=ckpt.get("vision_backbone", model_cfg.get("vision_backbone", "resnet50")),
        sensor_backbone=ckpt.get("sensor_backbone", model_cfg.get("sensor_backbone", "1d_cnn")),
        fusion_mode=ckpt.get("fusion_mode", model_cfg.get("fusion_mode", "gated")),
        num_classes=int(ckpt.get("num_classes", 2)),
        vision_out_dim=int(model_cfg.get("vision_out_dim", 256)),
        sensor_out_dim=int(model_cfg.get("sensor_out_dim", 128)),
        dropout=float(model_cfg.get("dropout", 0.3)),
        pretrained=False,
        use_timm=bool(model_cfg.get("use_timm", False)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    scaler_source: Union[str, Path, Dict[str, Any]]
    if args.scaler_stats:
        scaler_source = args.scaler_stats
    else:
        sibling = Path(args.checkpoint).parent / "scaler_stats.json"
        if sibling.exists():
            scaler_source = sibling
        elif "sensor_mean" in ckpt and "sensor_std" in ckpt:
            scaler_source = {
                "features": list(SENSOR_FEATURES),
                "mean": ckpt["sensor_mean"],
                "std": ckpt["sensor_std"],
            }
        else:
            raise FileNotFoundError("scaler_stats.json 또는 체크포인트 내 sensor_mean/std가 필요합니다.")

    with Image.open(args.image) as raw:
        raw_pil = raw.convert("RGB")
    img_tensor = img_tf(raw_pil)
    sensor_raw = _parse_sensor_from_json(args.json_path)
    sample_id = args.sample_id or Path(args.image).stem

    summary = extract_sample_xai(
        model=model,
        img_tensor=img_tensor,
        sensor_values=sensor_raw,
        scaler_stats=scaler_source,
        output_dir=out_dir,
        sample_id=sample_id,
        original_image=raw_pil,
        sensor_is_standardized=False,
        target_class=args.target_class,
        activation_threshold=float(args.activation_threshold),
        anomaly_sigma_threshold=float(args.anomaly_sigma_threshold),
        alpha=float(args.alpha),
        class_names=ckpt.get("class_names"),
    )
    print(f"[XAI DONE] Saved overlay & summary under: {out_dir}")
    return summary


if __name__ == "__main__":
    main()
