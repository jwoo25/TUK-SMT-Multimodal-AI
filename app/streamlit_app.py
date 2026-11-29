"""End-to-End SMT Multimodal Defect Diagnosis, XAI & RAG SOP Streamlit Dashboard.

Launch locally or on Colab/Server::

    streamlit run app/streamlit_app.py

Optional path overrides (strictly parameterized per GEMINI.md; no hardcoded absolute paths)::

    streamlit run app/streamlit_app.py -- \\
        --kb_dir knowledge_base \\
        --outputs_dir outputs \\
        --checkpoint outputs/exp_gated/best_model.pt

Core helper functions are intentionally decoupled from the Streamlit UI runtime so they can
be unit-tested offline in ``tests/test_rag_app.py`` even in minimal environments without GPU
or Streamlit installed.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from PIL import Image, ImageDraw

# Ensure repository root is importable when invoked via `streamlit run app/streamlit_app.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.rag.retriever import DEFAULT_MIN_SIMILARITY, SMTRAGRetriever
from src.rag.sop_generator import (
    NO_MATCH_MESSAGE,
    analyze_gate_weights,
    classify_sigma_band,
    generate_sop_from_query,
    generate_sop_report,
)

SENSOR_FEATURES: Tuple[str, ...] = (
    "temperature",
    "humidity",
    "vibration",
    "acceleration",
    "noise",
)
DEFAULT_SENSOR_SEQ_LEN: int = 5

DEFAULT_TRAIN_SCALER_STATS: Dict[str, Any] = {
    "fit_split": "train_only",
    "features": list(SENSOR_FEATURES),
    "mean": [24.5, 52.0, 0.30, 0.020, 68.0],
    "std": [0.8, 1.0, 0.02, 0.003, 0.7],
}

DEMO_SCENARIOS: Dict[str, Dict[str, Any]] = {
    "solder_short_high_humidity": {
        "title": "쇼트/브릿지 불량 + 고습(+2.8σ) 이상",
        "sample_id": "demo_short_humid_001",
        "pred_class": 1,
        "pred_label": "불량_납쇼트",
        "probs": [0.05, 0.95],
        "gates": {"g_v": 0.69, "g_s": 0.58},
        "peak_xy_norm": [0.52, 0.44],
        "cam_sigma": 0.16,
        "sensor_raw": [
            [24.6, 24.7, 24.9, 25.0, 24.8],  # temperature (~+0.6σ)
            [53.4, 54.0, 54.8, 54.5, 54.2],  # humidity (+2.8σ peak)
            [0.30, 0.31, 0.31, 0.30, 0.30],  # vibration (~+0.5σ)
            [0.020, 0.021, 0.021, 0.020, 0.020],  # acceleration
            [68.1, 68.3, 68.5, 68.2, 68.0],  # noise
        ],
        "defect_visual": "short",
    },
    "misalignment_high_vibration": {
        "title": "부품 위치 이탈/틀어짐 + 고진동(+3.1σ) 이상",
        "sample_id": "demo_shift_vib_002",
        "pred_class": 2,
        "pred_label": "불량_위치이탈",
        "probs": [0.04, 0.08, 0.88],
        "gates": {"g_v": 0.46, "g_s": 0.81},
        "peak_xy_norm": [0.64, 0.54],
        "cam_sigma": 0.18,
        "sensor_raw": [
            [24.5, 24.6, 24.5, 24.4, 24.5],  # temperature
            [52.1, 52.0, 51.9, 52.2, 52.0],  # humidity
            [0.31, 0.34, 0.362, 0.355, 0.33],  # vibration (+3.1σ peak)
            [0.021, 0.023, 0.027, 0.025, 0.022],  # acceleration (+2.33σ peak)
            [68.4, 69.0, 69.5, 69.1, 68.6],  # noise (+2.14σ peak)
        ],
        "defect_visual": "shift",
    },
    "cold_solder_low_temp": {
        "title": "냉납 불량 + 리플로우 저온(-2.75σ) 이상",
        "sample_id": "demo_cold_temp_003",
        "pred_class": 3,
        "pred_label": "불량_냉납",
        "probs": [0.06, 0.03, 0.03, 0.88],
        "gates": {"g_v": 0.62, "g_s": 0.74},
        "peak_xy_norm": [0.38, 0.56],
        "cam_sigma": 0.17,
        "sensor_raw": [
            [23.5, 22.9, 22.3, 22.5, 23.0],  # temperature (-2.75σ peak)
            [52.0, 51.8, 52.1, 52.0, 51.9],  # humidity
            [0.30, 0.31, 0.32, 0.31, 0.30],  # vibration
            [0.020, 0.020, 0.021, 0.020, 0.020],  # acceleration
            [68.0, 68.2, 68.1, 68.0, 68.1],  # noise
        ],
        "defect_visual": "cold",
    },
    "insufficient_solder_low_humidity": {
        "title": "미납/납부족 불량 + 저습(-2.4σ) 이상",
        "sample_id": "demo_insuff_dry_004",
        "pred_class": 4,
        "pred_label": "불량_미납",
        "probs": [0.07, 0.02, 0.02, 0.02, 0.87],
        "gates": {"g_v": 0.78, "g_s": 0.52},
        "peak_xy_norm": [0.35, 0.46],
        "cam_sigma": 0.15,
        "sensor_raw": [
            [24.4, 24.3, 24.2, 24.4, 24.5],  # temperature
            [50.4, 50.0, 49.6, 49.8, 50.1],  # humidity (-2.4σ peak)
            [0.30, 0.30, 0.31, 0.30, 0.30],  # vibration
            [0.020, 0.020, 0.020, 0.021, 0.020],  # acceleration
            [68.0, 68.1, 68.0, 67.9, 68.0],  # noise
        ],
        "defect_visual": "insufficient",
    },
    "normal_baseline": {
        "title": "정상 PCB (전 센서 정상 범위)",
        "sample_id": "demo_normal_005",
        "pred_class": 0,
        "pred_label": "Normal (0)",
        "probs": [0.98, 0.02],
        "gates": {"g_v": 0.72, "g_s": 0.68},
        "peak_xy_norm": [0.50, 0.50],
        "cam_sigma": 0.22,
        "sensor_raw": [
            [24.5, 24.6, 24.4, 24.5, 24.6],
            [52.0, 52.1, 51.9, 52.0, 52.1],
            [0.30, 0.30, 0.305, 0.30, 0.298],
            [0.020, 0.020, 0.0205, 0.020, 0.0198],
            [68.0, 68.1, 67.9, 68.0, 68.1],
        ],
        "defect_visual": "normal",
    },
}


# =====================================================================
# Pure Testable Helper Functions (Framework-Agnostic)
# =====================================================================
def parse_uploaded_sensor_json(
    json_payload: Union[str, bytes, Dict[str, Any]],
    sensor_features: Sequence[str] = SENSOR_FEATURES,
    seq_len: int = DEFAULT_SENSOR_SEQ_LEN,
) -> List[List[float]]:
    """Parse AI-Hub SMT sensor JSON (or flat channel dict) into a ``(5, T)`` float matrix.

    Supports:
    1. Official AI-Hub schema: ``{"sensor_data": [{"sensor_sequence": [{...}, ...]}]}``
    2. Direct sequence list: ``{"sensor_sequence": [{...}, ...]}``
    3. Channel-wise dict: ``{"temperature": [...], "humidity": [...], ...}``
    """
    if isinstance(json_payload, bytes):
        data = json.loads(json_payload.decode("utf-8"))
    elif isinstance(json_payload, str):
        data = json.loads(json_payload)
    elif isinstance(json_payload, dict):
        data = json_payload
    else:
        raise TypeError(f"지원하지 않는 JSON 입력 타입입니다: {type(json_payload)}")

    matrix: List[List[float]] = [[0.0] * int(seq_len) for _ in sensor_features]

    # Case 1: Official AI-Hub schema
    seq: Optional[List[Dict[str, Any]]] = None
    s_list = data.get("sensor_data")
    if isinstance(s_list, list) and s_list and isinstance(s_list[0], dict):
        cand = s_list[0].get("sensor_sequence")
        if isinstance(cand, list):
            seq = cand
    # Case 2: Direct sensor_sequence list
    if seq is None and isinstance(data.get("sensor_sequence"), list):
        seq = data["sensor_sequence"]

    if seq is not None:
        for t in range(min(len(seq), int(seq_len))):
            step = seq[t]
            if isinstance(step, dict):
                for c_idx, feat in enumerate(sensor_features):
                    val = step.get(feat, 0.0)
                    matrix[c_idx][t] = float(val) if val is not None else 0.0
        return matrix

    # Case 3: Channel-wise dictionary
    found_any = False
    for c_idx, feat in enumerate(sensor_features):
        vals = data.get(feat)
        if isinstance(vals, list):
            found_any = True
            for t in range(min(len(vals), int(seq_len))):
                matrix[c_idx][t] = float(vals[t]) if vals[t] is not None else 0.0
    if found_any:
        return matrix

    raise ValueError(
        "JSON에서 'sensor_data[0].sensor_sequence', 'sensor_sequence', 또는 5대 센서 채널 키를 찾을 수 없습니다."
    )


def compute_sensor_deviations_lightweight(
    sensor_values: Sequence[Sequence[float]],
    scaler_stats: Union[str, Path, Dict[str, Any]],
    anomaly_sigma_threshold: float = 2.0,
) -> Dict[str, Any]:
    """Compute Train-distribution ``±σ`` sensor deviations matching ``src.xai.gradcam`` schema.

    Works with pure Python stdlib so dashboard helpers and tests remain runnable even
    without NumPy/PyTorch installed.
    """
    if isinstance(scaler_stats, (str, Path)):
        with open(scaler_stats, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = dict(scaler_stats)

    features = list(payload.get("features", SENSOR_FEATURES))
    means = [float(v) for v in payload["mean"]]
    stds = [float(v) if abs(float(v)) >= 1e-8 else 1.0 for v in payload["std"]]

    if len(sensor_values) != len(features):
        raise ValueError(
            f"센서 채널 수 불일치: expected {len(features)}, got {len(sensor_values)}"
        )

    seq_len = len(sensor_values[0]) if sensor_values else 0
    per_sensor: Dict[str, Dict[str, Any]] = {}
    anomalous_sensors: List[str] = []
    most_deviated_sensor = features[0]
    max_abs_sigma = -1.0

    for idx, feat in enumerate(features):
        raw_ch = [float(v) for v in sensor_values[idx]]
        z_ch = [(v - means[idx]) / stds[idx] for v in raw_ch]
        abs_z = [abs(z) for z in z_ch]
        peak_t = max(range(len(abs_z)), key=lambda i: abs_z[i]) if abs_z else 0
        z_peak_signed = z_ch[peak_t] if z_ch else 0.0
        z_abs_max = abs_z[peak_t] if abs_z else 0.0
        z_mean = (sum(z_ch) / len(z_ch)) if z_ch else 0.0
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
            "train_mean": round(means[idx], 6),
            "train_std": round(stds[idx], 6),
            "sample_mean": round(sum(raw_ch) / max(len(raw_ch), 1), 6),
            "sample_min": round(min(raw_ch) if raw_ch else 0.0, 6),
            "sample_max": round(max(raw_ch) if raw_ch else 0.0, 6),
            "z_mean": round(z_mean, 4),
            "z_abs_max": round(z_abs_max, 4),
            "z_peak_signed": round(z_peak_signed, 4),
            "z_peak_timestep": int(peak_t),
            "z_series": [round(z, 4) for z in z_ch],
            "direction": direction,
            "is_anomalous": is_anom,
            "formatted_sigma": f"{z_peak_signed:+.2f}σ",
        }

    return {
        "features": features,
        "seq_len": int(seq_len),
        "anomaly_sigma_threshold": float(anomaly_sigma_threshold),
        "most_deviated_sensor": most_deviated_sensor,
        "max_abs_sigma": round(float(max_abs_sigma), 4),
        "anomalous_sensors": anomalous_sensors,
        "sensors": per_sensor,
    }


def _jet_rgb(val: float) -> Tuple[int, int, int]:
    """Pure-Python Jet colormap approximation for ``val in [0, 1]``."""
    v = max(0.0, min(1.0, float(val)))
    r = max(0.0, min(1.0, 1.5 - abs(4.0 * v - 3.0)))
    g = max(0.0, min(1.0, 1.5 - abs(4.0 * v - 2.0)))
    b = max(0.0, min(1.0, 1.5 - abs(4.0 * v - 1.0)))
    return int(round(r * 255)), int(round(g * 255)), int(round(b * 255))


def _render_synthetic_pcb_image(
    defect_visual: str = "short",
    image_size: int = 224,
) -> Image.Image:
    """Draw a clean synthetic SMT PCB inspection crop using Pillow for instant live demos."""
    size = int(image_size)
    img = Image.new("RGB", (size, size), (16, 78, 45))  # PCB solder-mask green
    draw = ImageDraw.Draw(img)

    # Subtle copper traces
    for offset in (26, 62, 162, 196):
        draw.line([(0, offset), (size, offset)], fill=(25, 102, 58), width=3)
        draw.line([(offset, 0), (offset, size)], fill=(25, 102, 58), width=2)

    # Silkscreen outline
    pad = int(size * 0.18)
    draw.rectangle([pad, pad, size - pad, size - pad], outline=(230, 235, 225), width=2)

    # Gold pads & silver leads along top/bottom of central SMD IC
    ic_l, ic_t, ic_r, ic_b = int(size * 0.30), int(size * 0.34), int(size * 0.70), int(size * 0.66)
    lead_xs = [int(ic_l + (ic_r - ic_l) * (i + 0.5) / 5.0) for i in range(5)]
    for lx in lead_xs:
        # Top pads + leads
        draw.rectangle([lx - 7, ic_t - 24, lx + 7, ic_t - 2], fill=(214, 178, 66))
        draw.rectangle([lx - 4, ic_t - 16, lx + 4, ic_t], fill=(198, 205, 212))
        # Bottom pads + leads
        draw.rectangle([lx - 7, ic_b + 2, lx + 7, ic_b + 24], fill=(214, 178, 66))
        draw.rectangle([lx - 4, ic_b, lx + 4, ic_b + 16], fill=(198, 205, 212))

    # Central IC package (shifted if defect_visual == "shift")
    shift_x, shift_y = (14, -8) if defect_visual == "shift" else (0, 0)
    draw.rectangle(
        [ic_l + shift_x, ic_t + shift_y, ic_r + shift_x, ic_b + shift_y],
        fill=(34, 38, 44),
        outline=(90, 96, 104),
        width=2,
    )
    # Pin-1 orientation dot
    draw.ellipse(
        [ic_l + shift_x + 8, ic_t + shift_y + 8, ic_l + shift_x + 18, ic_t + shift_y + 18],
        fill=(210, 210, 210),
    )

    # Defect-specific solder visual cues
    if defect_visual == "short":
        # Bright solder bridge connecting lead 2 & lead 3
        x1, x2 = lead_xs[2], lead_xs[3]
        draw.polygon(
            [(x1 - 3, ic_t - 14), (x2 + 3, ic_t - 14), (x2 + 2, ic_t - 4), (x1 - 2, ic_t - 4)],
            fill=(228, 232, 238),
        )
    elif defect_visual == "cold":
        # Dull grainy cold solder joint on bottom-left leads
        x0 = lead_xs[1]
        draw.ellipse([x0 - 11, ic_b + 2, x0 + 11, ic_b + 22], fill=(132, 134, 138), outline=(92, 94, 98))
    elif defect_visual == "insufficient":
        # Exposed copper pad with missing solder fillet on top-left lead
        x0 = lead_xs[0]
        draw.rectangle([x0 - 7, ic_t - 24, x0 + 7, ic_t - 2], fill=(184, 118, 48))

    return img


def _render_synthetic_gradcam_overlay(
    orig_img: Image.Image,
    peak_xy_norm: Sequence[float],
    cam_sigma: float = 0.16,
    alpha: float = 0.45,
    activation_threshold: float = 0.5,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Generate a smooth synthetic Grad-CAM heatmap overlay and activation statistics."""
    w, h = orig_img.size
    px = float(peak_xy_norm[0]) * (w - 1)
    py = float(peak_xy_norm[1]) * (h - 1)
    denom = max(2.0 * (float(cam_sigma) * max(w, h)) ** 2, 1.0)

    src_pixels = orig_img.convert("RGB").load()
    overlay_img = Image.new("RGB", (w, h))
    dst_pixels = overlay_img.load()

    active_pixels = 0
    total_pixels = w * h
    cam_sum = 0.0
    cam_max = 0.0
    min_ax, min_ay, max_ax, max_ay = w, h, -1, -1

    for y in range(h):
        dy2 = (y - py) ** 2
        for x in range(w):
            dx2 = (x - px) ** 2
            val = math.exp(-(dx2 + dy2) / denom)
            cam_sum += val
            if val > cam_max:
                cam_max = val
            if val >= activation_threshold:
                active_pixels += 1
                if x < min_ax:
                    min_ax = x
                if y < min_ay:
                    min_ay = y
                if x > max_ax:
                    max_ax = x
                if y > max_ay:
                    max_ay = y

            hr, hg, hb = _jet_rgb(val)
            sr, sg, sb = src_pixels[x, y]
            br = int(round((1.0 - alpha) * sr + alpha * hr))
            bg = int(round((1.0 - alpha) * sg + alpha * hg))
            bb = int(round((1.0 - alpha) * sb + alpha * hb))
            dst_pixels[x, y] = (br, bg, bb)

    area_ratio = active_pixels / max(total_pixels, 1)
    bbox = (
        [
            round(min_ax / max(w - 1, 1), 4),
            round(min_ay / max(h - 1, 1), 4),
            round(max_ax / max(w - 1, 1), 4),
            round(max_ay / max(h - 1, 1), 4),
        ]
        if active_pixels > 0
        else None
    )
    stats = {
        "activation_threshold": float(activation_threshold),
        "activation_area_ratio": round(area_ratio, 6),
        "activation_area_percent": round(area_ratio * 100.0, 4),
        "active_pixels": int(active_pixels),
        "total_pixels": int(total_pixels),
        "cam_mean": round(cam_sum / max(total_pixels, 1), 6),
        "cam_max": round(cam_max, 6),
        "peak_xy_norm": [round(float(peak_xy_norm[0]), 4), round(float(peak_xy_norm[1]), 4)],
        "active_bbox_norm": bbox,
    }
    return overlay_img, stats


def build_synthetic_demo_sample(
    scenario: str = "solder_short_high_humidity",
    image_size: int = 224,
    activation_threshold: float = 0.5,
    anomaly_sigma_threshold: float = 2.0,
) -> Dict[str, Any]:
    """Build a complete synthetic PCB + 5-sensor + Grad-CAM demo payload for instant presentation."""
    if scenario not in DEMO_SCENARIOS:
        raise ValueError(
            f"알 수 없는 데모 시나리오입니다: {scenario}. "
            f"지원 시나리오: {list(DEMO_SCENARIOS.keys())}"
        )
    spec = DEMO_SCENARIOS[scenario]
    orig_img = _render_synthetic_pcb_image(
        defect_visual=str(spec["defect_visual"]),
        image_size=image_size,
    )
    overlay_img, act_stats = _render_synthetic_gradcam_overlay(
        orig_img=orig_img,
        peak_xy_norm=spec["peak_xy_norm"],
        cam_sigma=float(spec["cam_sigma"]),
        activation_threshold=activation_threshold,
    )
    sensor_report = compute_sensor_deviations_lightweight(
        sensor_values=spec["sensor_raw"],
        scaler_stats=DEFAULT_TRAIN_SCALER_STATS,
        anomaly_sigma_threshold=anomaly_sigma_threshold,
    )
    probs = list(spec["probs"])
    pred_idx = int(spec["pred_class"])
    confidence = float(probs[pred_idx]) if 0 <= pred_idx < len(probs) else max(probs)

    xai_summary: Dict[str, Any] = {
        "sample_id": str(spec["sample_id"]),
        "prediction": {
            "pred_class": pred_idx,
            "pred_label": str(spec["pred_label"]),
            "target_class": pred_idx,
            "target_label": str(spec["pred_label"]),
            "probs": probs,
            "confidence": round(confidence, 6),
        },
        "gates": dict(spec["gates"]),
        "visual_xai": {
            "overlay_path": "",
            **act_stats,
        },
        "sensor_xai": sensor_report,
    }
    return {
        "scenario": scenario,
        "title": spec["title"],
        "original_image": orig_img,
        "overlay_image": overlay_img,
        "sensor_raw": spec["sensor_raw"],
        "scaler_stats": DEFAULT_TRAIN_SCALER_STATS,
        "xai_summary": xai_summary,
    }


def run_checkpoint_diagnosis(
    checkpoint_path: Union[str, Path],
    image: Image.Image,
    sensor_raw: Sequence[Sequence[float]],
    output_dir: Union[str, Path],
    sample_id: str = "uploaded_sample",
    scaler_stats_path: Optional[Union[str, Path]] = None,
    class_map_path: Optional[Union[str, Path]] = None,
    activation_threshold: float = 0.5,
    anomaly_sigma_threshold: float = 2.0,
) -> Dict[str, Any]:
    """Run real PyTorch checkpoint inference + Grad-CAM + ±σ analysis via ``src.xai.gradcam``."""
    try:
        import numpy as np
        import torch
        from torchvision import transforms

        from evaluate import load_checkpoint_bundle
        from src.data.augment import DEFAULT_IMAGENET_MEAN, DEFAULT_IMAGENET_STD
        from src.xai.gradcam import extract_sample_xai
    except ImportError as exc:
        raise RuntimeError(
            "실제 체크포인트(.pt) 추론을 실행하려면 PyTorch/Torchvision/NumPy가 설치된 환경이 필요합니다."
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = load_checkpoint_bundle(
        checkpoint_path=checkpoint_path,
        device=device,
        scaler_stats_path=scaler_stats_path,
        class_map_path=class_map_path,
    )
    img_size = int(bundle["image_size"])
    tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(DEFAULT_IMAGENET_MEAN), std=list(DEFAULT_IMAGENET_STD)),
        ]
    )
    rgb_img = image.convert("RGB")
    img_tensor = tf(rgb_img)
    sensor_np = np.asarray(sensor_raw, dtype=np.float32)
    scaler_dict = {
        "fit_split": "train_only",
        "features": list(bundle["sensor_features"]),
        "mean": bundle["sensor_mean"].tolist(),
        "std": bundle["sensor_std"].tolist(),
    }

    summary = extract_sample_xai(
        model=bundle["model"],
        img_tensor=img_tensor,
        sensor_values=sensor_np,
        scaler_stats=scaler_dict,
        output_dir=output_dir,
        sample_id=sample_id,
        original_image=rgb_img,
        sensor_is_standardized=False,
        activation_threshold=activation_threshold,
        anomaly_sigma_threshold=anomaly_sigma_threshold,
        class_names=bundle["class_names"],
    )
    overlay_img = Image.open(summary["visual_xai"]["overlay_path"]).convert("RGB")
    return {
        "original_image": rgb_img,
        "overlay_image": overlay_img,
        "xai_summary": summary,
        "model_meta": {
            "vision_backbone": bundle["vision_backbone"],
            "sensor_backbone": bundle["sensor_backbone"],
            "fusion_mode": bundle["fusion_mode"],
            "task": bundle["task"],
            "params_m": bundle["params_m"],
        },
    }


def run_diagnosis_and_rag(
    xai_summary: Dict[str, Any],
    kb_dir: Union[str, Path] = "knowledge_base",
    index_path: Optional[Union[str, Path]] = "outputs/rag_index.json",
    top_k: int = 3,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    use_llm: bool = False,
    force_rebuild_index: bool = False,
    report_output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Connect XAI diagnosis output directly to the RAG retriever and SOP report generator."""
    retriever = SMTRAGRetriever.from_knowledge_base(
        kb_dir=kb_dir,
        index_path=index_path,
        auto_sync=True,
        force_rebuild=force_rebuild_index,
    )
    sop_report = generate_sop_report(
        xai_summary=xai_summary,
        retriever=retriever,
        top_k=top_k,
        min_similarity=min_similarity,
        use_llm=use_llm,
        output_dir=report_output_dir,
    )
    return {
        "xai_summary": xai_summary,
        "sop_report": sop_report,
        "retriever_stats": retriever.get_stats(),
    }


def discover_experiment_artifacts(outputs_dir: Union[str, Path] = "outputs") -> Dict[str, List[Path]]:
    """Recursively scan ``outputs_dir`` for standard evaluation & benchmark artifacts."""
    root = Path(outputs_dir)
    found: Dict[str, List[Path]] = {
        "robustness_summary": [],
        "fn_analysis": [],
        "benchmark_latency": [],
        "confusion_matrix": [],
        "history": [],
    }
    if not root.exists():
        return found

    target_map = {
        "robustness_summary.csv": "robustness_summary",
        "fn_analysis.csv": "fn_analysis",
        "benchmark_latency.csv": "benchmark_latency",
        "confusion_matrix.png": "confusion_matrix",
        "history.csv": "history",
    }
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            key = target_map.get(fname)
            if key is not None:
                found[key].append(Path(dirpath) / fname)

    for key in found:
        found[key].sort(key=lambda p: p.as_posix())
    return found


def load_csv_records(csv_path: Union[str, Path]) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Load CSV headers and rows with automatic numeric parsing (zero pandas dependency)."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV 파일을 찾을 수 없습니다: {path}")

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows: List[Dict[str, Any]] = []
        for raw_row in reader:
            parsed: Dict[str, Any] = {}
            for k, v in raw_row.items():
                if v is None or v == "":
                    parsed[k] = None
                    continue
                try:
                    num = float(v)
                    parsed[k] = int(num) if (num.is_integer() and "." not in v and "e" not in v.lower()) else num
                except ValueError:
                    parsed[k] = v
            rows.append(parsed)
    return fieldnames, rows


# =====================================================================
# Matplotlib Plot Builders (ASCII-safe axis labels for Linux/Colab)
# =====================================================================
def _plot_gate_bar_chart(g_v: float, g_s: float) -> Any:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    labels = ["Visual Gate (g_v)", "Sensor Gate (g_s)"]
    vals = [float(g_v), float(g_s)]
    colors = ["#2563eb", "#0d9488"]
    bars = ax.bar(labels, vals, color=colors, width=0.48)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Gate Confidence (0 ~ 1)")
    ax.set_title("Gated Fusion Modality Contribution")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.03,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    fig.tight_layout()
    return fig


def _plot_sensor_sigma_chart(sensor_xai: Dict[str, Any]) -> Any:
    import matplotlib.pyplot as plt

    features = list(sensor_xai.get("features", SENSOR_FEATURES))
    sensors = sensor_xai.get("sensors", {}) or {}
    z_vals = [float(sensors.get(f, {}).get("z_peak_signed", 0.0)) for f in features]
    thr = float(sensor_xai.get("anomaly_sigma_threshold", 2.0))

    colors = []
    for z in z_vals:
        az = abs(z)
        if az >= 3.0:
            colors.append("#dc2626")  # Critical red
        elif az >= thr:
            colors.append("#f59e0b")  # Warning amber
        elif az >= 1.5:
            colors.append("#eab308")  # Watch yellow
        else:
            colors.append("#16a34a")  # Normal green

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    y_pos = list(range(len(features)))
    ax.barh(y_pos, z_vals, color=colors, height=0.55)
    ax.axvline(0.0, color="#334155", linewidth=1.0)
    ax.axvline(thr, color="#f59e0b", linestyle="--", linewidth=1.2, label=f"+/-{thr:.1f} sigma (Warning)")
    ax.axvline(-thr, color="#f59e0b", linestyle="--", linewidth=1.2)
    ax.axvline(3.0, color="#dc2626", linestyle=":", linewidth=1.2, label="+/-3.0 sigma (Critical)")
    ax.axvline(-3.0, color="#dc2626", linestyle=":", linewidth=1.2)

    limit = max(3.6, max((abs(z) for z in z_vals), default=0.0) + 0.7)
    ax.set_xlim(-limit, limit)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features)
    ax.invert_yaxis()
    ax.set_xlabel("Peak Signed Deviation (sigma vs Train)")
    ax.set_title("5-Channel SMT Sensor Deviation (+/- sigma)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    for idx, z in enumerate(z_vals):
        ha = "left" if z >= 0 else "right"
        offset = 0.08 if z >= 0 else -0.08
        ax.text(z + offset, idx, f"{z:+.2f}s", va="center", ha=ha, fontsize=9, fontweight="bold")

    fig.tight_layout()
    return fig


# =====================================================================
# Streamlit Dashboard Application Entry Point
# =====================================================================
def _parse_cli_defaults() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--kb_dir", type=str, default="knowledge_base")
    parser.add_argument("--outputs_dir", type=str, default="outputs")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--scaler_stats", type=str, default="")
    args, _ = parser.parse_known_args()
    return args


def render_streamlit_app() -> None:
    """Render the interactive 3-tab SMT Multimodal AI & RAG SOP Dashboard."""
    import streamlit as st

    try:
        import pandas as pd
    except ImportError:
        pd = None  # type: ignore[assignment]

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None  # type: ignore[assignment]

    cli_defaults = _parse_cli_defaults()

    st.set_page_config(
        page_title="TUK-SMT Multimodal AI 진단 & RAG SOP 대시보드",
        page_icon="🔬",
        layout="wide",
    )

    st.title("🔬 TUK-SMT Multimodal AI 실시간 불량 진단 & RAG SOP 대시보드")
    st.caption(
        "Vision(Grad-CAM) + 5대 설비 센서(±σ) + Gated Fusion(g_v/g_s) + 출처 기반 오프라인 RAG 공정 조치 엔진"
    )

    # -----------------------------------------------------------------
    # Sidebar Configuration
    # -----------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ 환경 및 모델 설정")
        kb_dir = st.text_input("지식 베이스 (`knowledge_base/`) 경로", value=cli_defaults.kb_dir)
        outputs_dir = st.text_input("실험 결과 (`outputs/`) 경로", value=cli_defaults.outputs_dir)
        index_path = str(Path(outputs_dir) / "rag_index.json")

        st.divider()
        st.subheader("🧠 체크포인트 설정 (선택)")
        ckpt_path = st.text_input(
            "모델 체크포인트 (`.pt`) 경로",
            value=cli_defaults.checkpoint,
            placeholder="예: outputs/exp_gated/best_model.pt",
        )
        scaler_path = st.text_input(
            "Train 전용 `scaler_stats.json` 경로",
            value=cli_defaults.scaler_stats,
            placeholder="미입력 시 체크포인트 동폴더 자동 탐색",
        )

        st.divider()
        st.subheader("📚 RAG 검색 설정")
        top_k = st.slider("검색 상위 청크 수 (Top-K)", min_value=1, max_value=6, value=3)
        min_sim = st.slider(
            "유사도 최소 임계치 (미만 시 환각 차단)",
            min_value=0.05,
            max_value=0.50,
            value=DEFAULT_MIN_SIMILARITY,
            step=0.01,
        )
        has_llm_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY"))
        use_llm = st.checkbox(
            "선택적 LLM 요약 사용 (API 키 설정 시)",
            value=False,
            disabled=not has_llm_key,
            help="GEMINI_API_KEY 또는 OPENAI_API_KEY 환경변수가 있을 때만 활성화됩니다.",
        )
        if not has_llm_key:
            st.info("오프라인 결정론적 근거 템플릿 모드로 동작 중 (API 키 미설정)")

        force_rebuild = st.button("🔄 지식 베이스 인덱스 재구축", use_container_width=True)

        st.divider()
        st.subheader("📥 입력 샘플 모드")
        sample_mode = st.radio(
            "진단 입력 방식 선택",
            options=["합성 샘플 즉시 시연 (Demo)", "이미지 + 센서 JSON 직접 업로드"],
            index=0,
        )

        selected_scenario = "solder_short_high_humidity"
        uploaded_img_file = None
        uploaded_json_file = None
        manual_pred_label = "Defect (1)"

        if sample_mode.startswith("합성"):
            scenario_keys = list(DEMO_SCENARIOS.keys())
            selected_scenario = st.selectbox(
                "시연 결함 시나리오",
                options=scenario_keys,
                format_func=lambda k: DEMO_SCENARIOS[k]["title"],
            )
        else:
            uploaded_img_file = st.file_uploader(
                "PCB 이미지 업로드 (.jpg / .jpeg / .png)",
                type=["jpg", "jpeg", "png"],
            )
            uploaded_json_file = st.file_uploader(
                "5초 센서 시계열 JSON 업로드 (.json)",
                type=["json"],
            )
            if not ckpt_path.strip():
                manual_pred_label = st.selectbox(
                    "체크포인트 미지정 시 시연용 결함 라벨",
                    options=[
                        "Defect (1)",
                        "불량_납쇼트",
                        "불량_미납",
                        "불량_과납",
                        "불량_위치이탈",
                        "불량_냉납",
                        "불량_역삽",
                        "Normal (0)",
                    ],
                )

    # -----------------------------------------------------------------
    # Execute Diagnosis + RAG Pipeline
    # -----------------------------------------------------------------
    diag_result: Optional[Dict[str, Any]] = None
    diag_error: Optional[str] = None

    if sample_mode.startswith("합성"):
        demo = build_synthetic_demo_sample(scenario=selected_scenario)
        orig_img = demo["original_image"]
        overlay_img = demo["overlay_image"]
        xai_summary = demo["xai_summary"]
        diag_result = {
            "original_image": orig_img,
            "overlay_image": overlay_img,
            "xai_summary": xai_summary,
            "mode_label": f"합성 데모 ({demo['title']})",
        }
    else:
        if uploaded_img_file is not None and uploaded_json_file is not None:
            try:
                orig_img = Image.open(io.BytesIO(uploaded_img_file.read())).convert("RGB")
                sensor_raw = parse_uploaded_sensor_json(uploaded_json_file.read())
                sample_stem = Path(uploaded_img_file.name).stem

                if ckpt_path.strip() and Path(ckpt_path.strip()).exists():
                    ckpt_out = run_checkpoint_diagnosis(
                        checkpoint_path=ckpt_path.strip(),
                        image=orig_img,
                        sensor_raw=sensor_raw,
                        output_dir=Path(outputs_dir) / "dashboard_xai",
                        sample_id=sample_stem,
                        scaler_stats_path=scaler_path.strip() or None,
                    )
                    diag_result = {
                        **ckpt_out,
                        "mode_label": f"체크포인트 추론 ({Path(ckpt_path.strip()).name})",
                    }
                else:
                    # Lightweight offline analysis when checkpoint is omitted
                    scaler_src: Union[str, Dict[str, Any]] = (
                        scaler_path.strip()
                        if (scaler_path.strip() and Path(scaler_path.strip()).exists())
                        else DEFAULT_TRAIN_SCALER_STATS
                    )
                    sensor_rep = compute_sensor_deviations_lightweight(
                        sensor_values=sensor_raw,
                        scaler_stats=scaler_src,
                    )
                    overlay_img, act_stats = _render_synthetic_gradcam_overlay(
                        orig_img=orig_img,
                        peak_xy_norm=[0.5, 0.5],
                    )
                    cleaned_manual = manual_pred_label.strip()
                    pred_cls = (
                        0
                        if (cleaned_manual.startswith("정상") or cleaned_manual.lower().startswith("normal"))
                        else 1
                    )
                    xai_summary = {
                        "sample_id": sample_stem,
                        "prediction": {
                            "pred_class": pred_cls,
                            "pred_label": manual_pred_label,
                            "target_class": pred_cls,
                            "target_label": manual_pred_label,
                            "probs": [0.95, 0.05] if pred_cls == 0 else [0.10, 0.90],
                            "confidence": 0.95 if pred_cls == 0 else 0.90,
                        },
                        "gates": {"g_v": 0.55, "g_s": 0.65 if sensor_rep["anomalous_sensors"] else 0.45},
                        "visual_xai": {"overlay_path": "", **act_stats},
                        "sensor_xai": sensor_rep,
                    }
                    diag_result = {
                        "original_image": orig_img,
                        "overlay_image": overlay_img,
                        "xai_summary": xai_summary,
                        "mode_label": "업로드 분석 (체크포인트 미지정 — 센서 실측 ±σ + 데모 시각 오버레이)",
                    }
            except Exception as exc:
                diag_error = f"업로드 파일 분석 중 오류가 발생했습니다: {exc}"

    rag_bundle: Optional[Dict[str, Any]] = None
    rag_error: Optional[str] = None
    if diag_result is not None:
        try:
            rag_bundle = run_diagnosis_and_rag(
                xai_summary=diag_result["xai_summary"],
                kb_dir=kb_dir,
                index_path=index_path,
                top_k=top_k,
                min_similarity=min_sim,
                use_llm=use_llm,
                force_rebuild_index=force_rebuild,
            )
        except Exception as exc:
            rag_error = f"RAG 인덱스/검색 오류: {exc}"

    # -----------------------------------------------------------------
    # 3 Main Tabs
    # -----------------------------------------------------------------
    tab1, tab2, tab3 = st.tabs(
        [
            "🔍 탭 1. 실시간 멀티모달 진단 & XAI",
            "📋 탭 2. RAG 공정 조치 SOP 리포트",
            "📊 탭 3. 실험·벤치마크 결과 뷰어",
        ]
    )

    # ==================== TAB 1 ====================
    with tab1:
        if diag_error:
            st.error(diag_error)
        elif diag_result is None:
            st.info("사이드바에서 PCB 이미지와 센서 JSON 파일을 모두 업로드하거나 '합성 샘플 즉시 시연' 모드를 선택하세요.")
        else:
            xai = diag_result["xai_summary"]
            pred = xai["prediction"]
            vis = xai["visual_xai"]
            sen = xai["sensor_xai"]
            gate_info = analyze_gate_weights(xai.get("gates"))

            st.caption(f"실행 모드: **{diag_result['mode_label']}** | 샘플 ID: `{xai['sample_id']}`")

            # Top KPI Cards
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("예측 클래스", str(pred["pred_label"]))
            c2.metric("예측 신뢰도", f"{float(pred['confidence']) * 100.0:.2f}%")
            c3.metric(
                "Visual Gate (g_v)",
                f"{gate_info['g_v']:.4f}" if gate_info["available"] else "N/A",
            )
            c4.metric(
                "Sensor Gate (g_s)",
                f"{gate_info['g_s']:.4f}" if gate_info["available"] else "N/A",
            )
            c5.metric(
                "이상 센서 (±2σ 초과)",
                f"{len(sen.get('anomalous_sensors', []))} / {len(sen.get('features', SENSOR_FEATURES))}",
            )

            # Row 1: Original PCB vs Grad-CAM Overlay
            col_img1, col_img2 = st.columns(2)
            with col_img1:
                st.subheader("원본 PCB 이미지")
                st.image(diag_result["original_image"], use_container_width=True)
            with col_img2:
                st.subheader("Grad-CAM 히트맵 오버레이")
                st.image(diag_result["overlay_image"], use_container_width=True)
                st.caption(
                    f"활성화 면적 비율 (≥{vis.get('activation_threshold', 0.5):.2f}): "
                    f"**{vis.get('activation_area_percent', 0.0):.2f}%** | "
                    f"피크 좌표: `{vis.get('peak_xy_norm')}`"
                )

            st.divider()

            # Row 2: Modality Gate Chart & 5-Sensor ±σ Deviation Chart
            col_g, col_s = st.columns([1, 1.35])
            with col_g:
                st.subheader("Gated Fusion 모달 기여도 (`g_v` vs `g_s`)")
                if gate_info["available"]:
                    if plt is not None:
                        fig_g = _plot_gate_bar_chart(gate_info["g_v"], gate_info["g_s"])
                        st.pyplot(fig_g, clear_figure=True)
                        plt.close(fig_g)
                    else:
                        st.bar_chart({"g_v": [gate_info["g_v"]], "g_s": [gate_info["g_s"]]})
                    st.info(f"**{gate_info['pattern_ko']}**\n\n{gate_info['summary']}")
                else:
                    st.warning("현재 모델/샘플은 Gated Fusion 게이트 가중치(`g_v`, `g_s`)를 포함하지 않습니다.")

            with col_s:
                st.subheader("5대 설비 센서 Train 분포 대비 `±σ` 이탈")
                if plt is not None:
                    fig_s = _plot_sensor_sigma_chart(sen)
                    st.pyplot(fig_s, clear_figure=True)
                    plt.close(fig_s)
                else:
                    z_map = {
                        f: sen.get("sensors", {}).get(f, {}).get("z_peak_signed", 0.0)
                        for f in sen.get("features", SENSOR_FEATURES)
                    }
                    st.bar_chart(z_map)

                sensor_table_rows = []
                for feat in sen.get("features", SENSOR_FEATURES):
                    info = sen.get("sensors", {}).get(feat, {})
                    sensor_table_rows.append(
                        {
                            "센서": feat,
                            "실측 평균": round(float(info.get("sample_mean", 0.0)), 4),
                            "Train 평균": round(float(info.get("train_mean", 0.0)), 4),
                            "최대 이탈 (±σ)": info.get("formatted_sigma", "0.00σ"),
                            "피크 시점": f"t={info.get('z_peak_timestep', 0)}",
                            "등급": classify_sigma_band(float(info.get("z_abs_max", 0.0))),
                        }
                    )
                st.dataframe(sensor_table_rows, use_container_width=True, hide_index=True)

    # ==================== TAB 2 ====================
    with tab2:
        if rag_error:
            st.error(rag_error)
        elif rag_bundle is None:
            st.info("탭 1에서 진단 샘플이 준비되면 매뉴얼 근거 기반 SOP 리포트가 자동 생성됩니다.")
        else:
            report = rag_bundle["sop_report"]
            stats = rag_bundle["retriever_stats"]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("색인 매뉴얼 문서", f"{stats['num_documents']}건 ({stats['num_chunks']} 청크)")
            m2.metric("최고 검색 유사도", f"{report['best_similarity']:.4f}")
            m3.metric("근거 일치 여부", "일치" if report["has_matching_sop"] else "미일치 (차단)")
            m4.metric("생성 엔진", report["generation_mode"])

            if not report["has_matching_sop"]:
                st.warning(f"⚠️ {NO_MATCH_MESSAGE} (유사도 임계치 {report['min_similarity']:.2f} 미만)")

            st.subheader("📎 검색된 매뉴얼 근거 청크")
            chunks = report.get("retrieved_chunks", [])
            if not chunks:
                st.info("유사도 임계치 이상으로 검색된 매뉴얼 청크가 없습니다.")
            else:
                for idx, ch in enumerate(chunks, start=1):
                    with st.expander(
                        f"#{idx} | 유사도 {ch['score']:.4f} | {ch['citation']}",
                        expanded=(idx == 1),
                    ):
                        st.caption(
                            f"Chunk ID: `{ch['chunk_id']}` | TF-IDF: `{ch['tfidf_cosine']:.4f}` | "
                            f"BM25: `{ch['bm25_score']:.4f}` | 매칭 키워드: `{', '.join(ch.get('matched_terms', []))}`"
                        )
                        st.markdown(ch["text"])

            st.divider()
            st.subheader("📝 출처 기반 XAI-SOP 조치 리포트")
            st.markdown(report["markdown"])

            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    label="⬇️ SOP 리포트 Markdown 다운로드 (.md)",
                    data=report["markdown"].encode("utf-8"),
                    file_name=f"{report['sample_id']}_sop_report.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with dl2:
                st.download_button(
                    label="⬇️ SOP 리포트 JSON 다운로드 (.json)",
                    data=json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8"),
                    file_name=f"{report['sample_id']}_sop_report.json",
                    mime="application/json",
                    use_container_width=True,
                )

            st.divider()
            st.subheader("🔎 자유 질의 매뉴얼 검색 / 환각 차단 테스트")
            free_query = st.text_input(
                "직접 질의 입력 (예: '냉납 리플로우 조치' 또는 매뉴얼 외 질의 '김치찌개 레시피')",
                value="",
            )
            if free_query.strip():
                retriever = SMTRAGRetriever.from_knowledge_base(
                    kb_dir=kb_dir,
                    index_path=index_path,
                    auto_sync=True,
                )
                q_res = generate_sop_from_query(
                    query=free_query.strip(),
                    retriever=retriever,
                    top_k=top_k,
                    min_similarity=min_sim,
                    use_llm=use_llm,
                )
                if not q_res["has_matching_sop"]:
                    st.warning(f"⚠️ {NO_MATCH_MESSAGE} (최고 유사도: {q_res['best_similarity']:.4f})")
                st.markdown(q_res["markdown"])

    # ==================== TAB 3 ====================
    with tab3:
        st.subheader(f"📂 실험·벤치마크 산출물 자동 탐색 (`{outputs_dir}`)")
        artifacts = discover_experiment_artifacts(outputs_dir)
        total_found = sum(len(v) for v in artifacts.values())

        if total_found == 0:
            st.info(
                f"`{outputs_dir}` 폴더에서 실험 산출물(`robustness_summary.csv`, `fn_analysis.csv`, "
                "`benchmark_latency.csv`, `confusion_matrix.png`)을 아직 찾지 못했습니다.\n\n"
                "아래 CLI 명령으로 실험 및 벤치마크를 실행하면 이 탭에 자동으로 시각화됩니다:\n"
                "```bash\n"
                "python train.py --config configs/default.yaml --data_dir data/smt_data --output_dir outputs/exp_gated\n"
                "python evaluate.py --checkpoint outputs/exp_gated/best_model.pt --data_dir data/smt_data --output_dir outputs/exp_gated/eval\n"
                "python export_onnx.py --checkpoint outputs/exp_gated/best_model.pt --data_dir data/smt_data --output_dir outputs/exp_gated/onnx\n"
                "```"
            )
        else:
            # 1. Robustness Summary
            if artifacts["robustness_summary"]:
                st.markdown("### 1) 악조건 강건성 평가 (`robustness_summary.csv`)")
                sel_rob = st.selectbox(
                    "robustness_summary.csv 선택",
                    options=artifacts["robustness_summary"],
                    format_func=lambda p: p.as_posix(),
                )
                _, rob_rows = load_csv_records(sel_rob)
                st.dataframe(rob_rows, use_container_width=True)
                if plt is not None and rob_rows and "condition" in rob_rows[0] and "f1" in rob_rows[0]:
                    conds = [str(r["condition"]) for r in rob_rows]
                    f1s = [float(r["f1"]) if r["f1"] is not None else 0.0 for r in rob_rows]
                    fig, ax = plt.subplots(figsize=(8.0, 3.6))
                    ax.bar(range(len(conds)), f1s, color="#2563eb")
                    ax.set_xticks(range(len(conds)))
                    ax.set_xticklabels(conds, rotation=35, ha="right", fontsize=8)
                    ax.set_ylim(0.0, 1.05)
                    ax.set_ylabel("F1 Score")
                    ax.set_title("Harsh-Environment Robustness Benchmark (F1)")
                    ax.grid(axis="y", linestyle="--", alpha=0.35)
                    fig.tight_layout()
                    st.pyplot(fig, clear_figure=True)
                    plt.close(fig)

                    # Modality Gate Shift Plot if available
                    if rob_rows[0].get("g_v_mean") is not None and rob_rows[0].get("g_s_mean") is not None:
                        gvs = [float(r["g_v_mean"]) for r in rob_rows]
                        gss = [float(r["g_s_mean"]) for r in rob_rows]
                        fig2, ax2 = plt.subplots(figsize=(8.0, 3.2))
                        ax2.plot(range(len(conds)), gvs, marker="o", label="g_v_mean (Vision)")
                        ax2.plot(range(len(conds)), gss, marker="s", label="g_s_mean (Sensor)")
                        ax2.set_xticks(range(len(conds)))
                        ax2.set_xticklabels(conds, rotation=35, ha="right", fontsize=8)
                        ax2.set_ylim(0.0, 1.05)
                        ax2.set_ylabel("Mean Gate Weight")
                        ax2.set_title("Dynamic Gated Fusion Shift Across Degradations")
                        ax2.legend()
                        ax2.grid(True, linestyle="--", alpha=0.35)
                        fig2.tight_layout()
                        st.pyplot(fig2, clear_figure=True)
                        plt.close(fig2)

            # 2. False-Negative Anatomy
            if artifacts["fn_analysis"]:
                st.markdown("### 2) 미검출(FN) 오분류 해부 (`fn_analysis.csv`)")
                sel_fn = st.selectbox(
                    "fn_analysis.csv 선택",
                    options=artifacts["fn_analysis"],
                    format_func=lambda p: p.as_posix(),
                )
                _, fn_rows = load_csv_records(sel_fn)
                st.caption(f"총 추출된 FN 샘플 수: **{len(fn_rows)}건**")
                st.dataframe(fn_rows, use_container_width=True)
                if fn_rows and "true_defect_label" in fn_rows[0]:
                    counts: Dict[str, int] = {}
                    for r in fn_rows:
                        lbl = str(r.get("true_defect_label", "unknown"))
                        counts[lbl] = counts.get(lbl, 0) + 1
                    st.bar_chart(counts)

            # 3. ONNX Latency & Size Benchmark
            if artifacts["benchmark_latency"]:
                st.markdown("### 3) ONNX 경량화 및 배치=1 지연시간 벤치마크 (`benchmark_latency.csv`)")
                sel_lat = st.selectbox(
                    "benchmark_latency.csv 선택",
                    options=artifacts["benchmark_latency"],
                    format_func=lambda p: p.as_posix(),
                )
                _, lat_rows = load_csv_records(sel_lat)
                st.dataframe(lat_rows, use_container_width=True)
                if plt is not None and lat_rows and "variant" in lat_rows[0]:
                    valid_lat = [r for r in lat_rows if r.get("latency_mean_ms") is not None]
                    if valid_lat:
                        variants = [str(r["variant"]) for r in valid_lat]
                        lat_ms = [float(r["latency_mean_ms"]) for r in valid_lat]
                        sizes = [float(r.get("model_size_mb") or 0.0) for r in valid_lat]
                        fig_l, (ax_l1, ax_l2) = plt.subplots(1, 2, figsize=(9.0, 3.3))
                        ax_l1.bar(variants, lat_ms, color="#0d9488")
                        ax_l1.set_title("Batch=1 Mean Latency (ms)")
                        ax_l1.set_ylabel("ms / image")
                        ax_l1.tick_params(axis="x", rotation=25)
                        ax_l1.grid(axis="y", linestyle="--", alpha=0.35)

                        ax_l2.bar(variants, sizes, color="#6366f1")
                        ax_l2.set_title("Model Artifact Size (MB)")
                        ax_l2.set_ylabel("MB")
                        ax_l2.tick_params(axis="x", rotation=25)
                        ax_l2.grid(axis="y", linestyle="--", alpha=0.35)
                        fig_l.tight_layout()
                        st.pyplot(fig_l, clear_figure=True)
                        plt.close(fig_l)

            # 4. Confusion Matrices
            if artifacts["confusion_matrix"]:
                st.markdown("### 4) 혼동 행렬 (`confusion_matrix.png`)")
                cols = st.columns(min(2, len(artifacts["confusion_matrix"])))
                for idx, cm_path in enumerate(artifacts["confusion_matrix"]):
                    with cols[idx % len(cols)]:
                        st.image(str(cm_path), caption=cm_path.as_posix(), use_container_width=True)


def _is_running_in_streamlit() -> bool:
    """Return True only when executed inside a live Streamlit ScriptRunContext."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__":
    if _is_running_in_streamlit():
        render_streamlit_app()
    else:
        print(
            "이 스크립트는 Streamlit 대시보드입니다. 다음 명령으로 실행하세요:\n"
            "  streamlit run app/streamlit_app.py"
        )
