"""Reproducible Harsh-Environment Degradation Benchmark Module for SMT Multimodal AI.

Applies strictly deterministic, sample-keyed industrial sensor and vision degradations
to the **sealed independent Test set** (5,135 AI-Hub SMT Validation pairs) so that
robustness experiments across backbones, fusion modes, and papers are 100% reproducible.

Design Guarantees (GEMINI.md compliant)
---------------------------------------
1. **Zero Data Leakage**:
   - Operates exclusively on the sealed independent Test split (original ``Validation``).
   - Never fits any scaler or tunes thresholds on Test; expects Train-only ``sensor_mean``
     and ``sensor_std`` (loaded from ``scaler_stats.json`` or checkpoint metadata).
   - Never mutates underlying parsed record dictionaries in place.
2. **Bit-for-Bit Deterministic Reproducibility**:
   - Per-sample randomness is derived via cryptographic BLAKE2b hashing of
     ``(seed, degradation, severity, sample_key)`` into an isolated ``np.random.Generator``.
   - Produces identical degraded tensors regardless of ``batch_size``, ``num_workers``,
     or sample iteration order.
3. **Supported Industrial Degradation Scenarios (``--severity 1, 2, 3``)**:
   - **Vision Degradations** (applied on resized RGB images before ImageNet normalization):
     * ``gaussian_blur``: Optical lens defocus / smudge (``sigma = 1.5 / 3.0 / 5.0``).
     * ``illumination_shift``: Factory lighting overexposure or blackout
       (severity 1: ``1.5x+15`` or ``0.55x``; severity 2: ``2.2x+35`` or ``0.30x``;
       severity 3: ``3.2x+65`` or ``0.12x``).
     * ``occlusion``: Random rectangular masking (Random Erasing / Cutout with black or
       image-mean patch) simulating occluded PCB components or fixtures
       (severity 1: ~10% area; severity 2: ~25% area; severity 3: ~40% area).
   - **Sensor Degradations** (applied on Train-standardized ``(5, T)`` sensor arrays):
     * ``sensor_noise``: Severe additive Gaussian interference
       (``sigma = 0.5 / 1.5 / 3.0`` in standard-deviation units).
     * ``channel_dropout``: Specific sensor channel loss via 0-Masking
       (drops ``1 / 2 / 3`` of the 5 channels per sample, or user-specified channels).
     * ``sensor_full_dropout``: Complete sensor outage / communication failure
       (100% 0-Masking across all 5 channels and all timesteps ``T``).

CLI Usage (Paper Reproducibility Script)
----------------------------------------
List exact severity preset table::

    python -m src.benchmark.degradation --list_presets

Verify reproducibility & export degradation manifest / preview images::

    python -m src.benchmark.degradation \\
        --data_dir data/smt_data \\
        --scaler_stats outputs/exp_gated/scaler_stats.json \\
        --degradation gaussian_blur --severity 2 --seed 42 \\
        --output_dir outputs/degradation_preview --num_preview 4

Offline dry-run verification (synthetic data, no 6GB dataset required)::

    python -m src.benchmark.degradation --dry_run --degradation sensor_noise --severity 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm.auto import tqdm

from src.data.augment import DEFAULT_IMAGENET_MEAN, DEFAULT_IMAGENET_STD
from src.data.dataset import (
    VALID_TASKS,
    load_class_map,
    resolve_representative_category_id,
)
from src.data.indexing import (
    DEFAULT_SENSOR_SEQ_LEN,
    EXPECTED_FULL_COUNTS,
    SENSOR_FEATURES,
    _discover_files,
    load_scaler_stats,
    normalize_sample_id,
    parse_single_json,
)

# =====================================================================
# Constants & Documented Severity Preset Table (Paper Appendix Ready)
# =====================================================================
IMAGE_DEGRADATIONS: Tuple[str, ...] = (
    "gaussian_blur",
    "illumination_shift",
    "occlusion",
)

SENSOR_DEGRADATIONS: Tuple[str, ...] = (
    "sensor_noise",
    "channel_dropout",
    "sensor_full_dropout",
)

ALL_DEGRADATIONS: Tuple[str, ...] = IMAGE_DEGRADATIONS + SENSOR_DEGRADATIONS
VALID_DEGRADATION_NAMES: Tuple[str, ...] = ("clean",) + ALL_DEGRADATIONS
VALID_SEVERITIES: Tuple[int, ...] = (1, 2, 3)
VALID_ILLUMINATION_MODES: Tuple[str, ...] = ("mixed", "overexposure", "underexposure")
VALID_OCCLUSION_FILLS: Tuple[str, ...] = ("black", "mean")

DEGRADATION_SEVERITY_PRESETS: Dict[str, Dict[int, Dict[str, Any]]] = {
    "gaussian_blur": {
        1: {"radius": 1.5, "description": "Mild optical defocus (Gaussian sigma=1.5px)"},
        2: {"radius": 3.0, "description": "Moderate lens blur (Gaussian sigma=3.0px)"},
        3: {"radius": 5.0, "description": "Severe lens blur / smudge (Gaussian sigma=5.0px)"},
    },
    "illumination_shift": {
        1: {
            "over_gain": 1.50,
            "over_bias": 15.0,
            "under_gain": 0.55,
            "description": "Mild overexposure (1.50x+15) / underexposure (0.55x)",
        },
        2: {
            "over_gain": 2.20,
            "over_bias": 35.0,
            "under_gain": 0.30,
            "description": "Moderate glare (2.20x+35) / dim lighting (0.30x)",
        },
        3: {
            "over_gain": 3.20,
            "over_bias": 65.0,
            "under_gain": 0.12,
            "description": "Severe white-out (3.20x+65) / near blackout (0.12x)",
        },
    },
    "occlusion": {
        1: {
            "area_ratio": 0.10,
            "description": "Mild random rectangular occlusion (~10% image area)",
        },
        2: {
            "area_ratio": 0.25,
            "description": "Moderate random rectangular occlusion (~25% image area)",
        },
        3: {
            "area_ratio": 0.40,
            "description": "Severe random rectangular occlusion (~40% image area)",
        },
    },
    "sensor_noise": {
        1: {"sigma": 0.5, "description": "Strong additive Gaussian noise (sigma=0.5 std)"},
        2: {"sigma": 1.5, "description": "Severe additive Gaussian noise (sigma=1.5 std)"},
        3: {"sigma": 3.0, "description": "Extreme additive Gaussian noise (sigma=3.0 std)"},
    },
    "channel_dropout": {
        1: {"num_channels": 1, "description": "1 of 5 sensor channels zero-masked"},
        2: {"num_channels": 2, "description": "2 of 5 sensor channels zero-masked"},
        3: {"num_channels": 3, "description": "3 of 5 sensor channels zero-masked"},
    },
    "sensor_full_dropout": {
        1: {"num_channels": 5, "description": "Complete 5/5 sensor outage (100% 0-Masking)"},
        2: {"num_channels": 5, "description": "Complete 5/5 sensor outage (100% 0-Masking)"},
        3: {"num_channels": 5, "description": "Complete 5/5 sensor outage (100% 0-Masking)"},
    },
}


@dataclass(frozen=True)
class DegradationSpec:
    """Immutable specification of a single reproducible benchmark degradation condition."""

    name: str = "clean"
    severity: int = 0
    seed: int = 42
    illumination_mode: str = "mixed"
    dropout_channels: Optional[Tuple[int, ...]] = None
    occlusion_fill: str = "black"

    def __post_init__(self) -> None:
        validate_degradation_params(
            degradation=self.name,
            severity=self.severity,
            illumination_mode=self.illumination_mode,
            dropout_channels=self.dropout_channels,
            occlusion_fill=self.occlusion_fill,
        )

    @property
    def condition_id(self) -> str:
        """Canonical condition label used in CSV/JSON benchmark reports."""
        if self.name == "clean":
            return "clean"
        return f"{self.name}_s{self.severity}"

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["condition_id"] = self.condition_id
        if self.name in DEGRADATION_SEVERITY_PRESETS and self.severity in DEGRADATION_SEVERITY_PRESETS[self.name]:
            payload["preset"] = DEGRADATION_SEVERITY_PRESETS[self.name][self.severity]
        return payload


# =====================================================================
# Validation & Deterministic Sample-Keyed Seeding
# =====================================================================
def resolve_channel_indices(
    dropout_channels: Optional[Sequence[Union[int, str]]],
    sensor_features: Sequence[str] = SENSOR_FEATURES,
) -> Optional[Tuple[int, ...]]:
    """Resolve user-provided channel names or indices into sorted unique integer indices."""
    if dropout_channels is None:
        return None
    name_to_idx = {str(name).strip().lower(): idx for idx, name in enumerate(sensor_features)}
    num_channels = len(sensor_features)
    resolved: List[int] = []
    for item in dropout_channels:
        if isinstance(item, int) and not isinstance(item, bool):
            idx = item
        else:
            tok = str(item).strip().lower()
            if tok.isdigit():
                idx = int(tok)
            elif tok in name_to_idx:
                idx = name_to_idx[tok]
            else:
                raise ValueError(
                    f"알 수 없는 센서 채널입니다: '{item}'. "
                    f"허용 채널: {list(sensor_features)} 또는 0~{num_channels - 1}"
                )
        if not (0 <= idx < num_channels):
            raise ValueError(
                f"센서 채널 인덱스는 0~{num_channels - 1} 범위여야 합니다. 받은 값: {idx}"
            )
        if idx not in resolved:
            resolved.append(idx)
    return tuple(sorted(resolved))


def validate_degradation_params(
    degradation: str,
    severity: int,
    illumination_mode: str = "mixed",
    dropout_channels: Optional[Sequence[Union[int, str]]] = None,
    occlusion_fill: str = "black",
) -> None:
    """Validate degradation name, severity level, and optional parameters."""
    if degradation not in VALID_DEGRADATION_NAMES:
        raise ValueError(
            f"지원하지 않는 degradation 유형입니다: '{degradation}'. "
            f"허용 값: {VALID_DEGRADATION_NAMES}"
        )
    if degradation == "clean":
        if severity not in (0, 1, 2, 3):
            raise ValueError(f"clean 조건의 severity는 0~3이어야 합니다. 받은 값: {severity}")
    else:
        if severity not in VALID_SEVERITIES:
            raise ValueError(
                f"degradation='{degradation}'의 severity는 {VALID_SEVERITIES} 중 하나여야 합니다. "
                f"받은 값: {severity}"
            )
    if illumination_mode not in VALID_ILLUMINATION_MODES:
        raise ValueError(
            f"지원하지 않는 illumination_mode입니다: '{illumination_mode}'. "
            f"허용 값: {VALID_ILLUMINATION_MODES}"
        )
    if occlusion_fill not in VALID_OCCLUSION_FILLS:
        raise ValueError(
            f"지원하지 않는 occlusion_fill입니다: '{occlusion_fill}'. "
            f"허용 값: {VALID_OCCLUSION_FILLS}"
        )
    if dropout_channels is not None:
        resolve_channel_indices(dropout_channels)


def derive_sample_seed(
    base_seed: int,
    sample_key: Union[str, int],
    degradation: str,
    severity: int,
) -> int:
    """Derive a process-independent 64-bit integer seed using BLAKE2b.

    Guarantees identical degradation output for a given ``(base_seed, sample_key,
    degradation, severity)`` regardless of batching, worker count, or OS process hash seed.
    """
    token = f"{int(base_seed)}|{degradation}|{int(severity)}|{sample_key}".encode("utf-8")
    digest = hashlib.blake2b(token, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


# =====================================================================
# Core Image & Sensor Degradation Primitives
# =====================================================================
def apply_image_degradation(
    image: Image.Image,
    degradation: str,
    severity: int = 2,
    seed: int = 42,
    sample_key: Union[str, int] = 0,
    illumination_mode: str = "mixed",
    occlusion_fill: str = "black",
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Apply a deterministic vision degradation to an RGB ``PIL.Image`` and return metadata.

    Args:
        image: Input RGB ``PIL.Image`` (recommended: already resized to model ``image_size``).
        degradation: One of ``"clean"``, ``"gaussian_blur"``, ``"illumination_shift"``,
            ``"occlusion"`` (sensor-only degradation names pass the image through unchanged).
        severity: Degradation strength in ``{1, 2, 3}`` (or ``0`` for ``"clean"``).
        seed: Base deterministic seed (default ``42``).
        sample_key: Unique sample identifier (e.g., canonical ``record["id"]``) for
            order-independent per-sample reproducibility.
        illumination_mode: ``"mixed"`` (deterministic 50/50 overexposure/underexposure per
            sample), ``"overexposure"``, or ``"underexposure"``.
        occlusion_fill: Patch fill mode for ``"occlusion"`` (``"black"`` or ``"mean"``).

    Returns:
        ``(degraded_rgb_image, metadata_dict)``
    """
    validate_degradation_params(
        degradation=degradation,
        severity=severity,
        illumination_mode=illumination_mode,
        occlusion_fill=occlusion_fill,
    )
    rgb = image.convert("RGB")

    if degradation == "clean" or degradation not in IMAGE_DEGRADATIONS:
        return rgb.copy(), {"degradation": degradation, "severity": int(severity), "applied_to": "none"}

    if degradation == "gaussian_blur":
        radius = float(DEGRADATION_SEVERITY_PRESETS["gaussian_blur"][severity]["radius"])
        blurred = rgb.filter(ImageFilter.GaussianBlur(radius=radius))
        return blurred, {
            "degradation": "gaussian_blur",
            "severity": int(severity),
            "applied_to": "image",
            "radius": radius,
        }

    if degradation == "occlusion":
        preset = DEGRADATION_SEVERITY_PRESETS["occlusion"][severity]
        area_ratio = float(preset["area_ratio"])
        rng = np.random.default_rng(
            derive_sample_seed(seed, sample_key, "occlusion", severity)
        )
        arr = np.asarray(rgb, dtype=np.uint8).copy()
        h, w = arr.shape[:2]
        target_area = area_ratio * float(h * w)

        # Sample patch aspect ratio (patch_h / patch_w) within feasible bounds so patch fits inside (h, w)
        min_aspect = max(0.5, target_area / max(float(w * w), 1.0))
        max_aspect = min(2.0, float(h * h) / max(target_area, 1.0))
        if min_aspect <= max_aspect:
            log_aspect = float(rng.uniform(np.log(min_aspect), np.log(max_aspect)))
            aspect = float(np.exp(log_aspect))
        else:
            aspect = float(h) / max(float(w), 1.0)

        patch_h = int(np.clip(round(np.sqrt(target_area * aspect)), 1, h))
        patch_w = int(np.clip(round(target_area / max(patch_h, 1)), 1, w))
        y0 = int(rng.integers(0, h - patch_h + 1))
        x0 = int(rng.integers(0, w - patch_w + 1))

        if occlusion_fill == "mean":
            fill_val = np.rint(arr.mean(axis=(0, 1))).astype(np.uint8)
        else:
            fill_val = np.zeros(3, dtype=np.uint8)

        arr[y0 : y0 + patch_h, x0 : x0 + patch_w, :] = fill_val
        actual_ratio = float(patch_h * patch_w) / float(h * w)
        return Image.fromarray(arr, mode="RGB"), {
            "degradation": "occlusion",
            "severity": int(severity),
            "applied_to": "image",
            "target_area_ratio": area_ratio,
            "actual_area_ratio": round(actual_ratio, 6),
            "bbox": [x0, y0, patch_w, patch_h],
            "fill_mode": occlusion_fill,
        }

    # illumination_shift: overexposure (glare/white-out) or underexposure (dim/blackout)
    preset = DEGRADATION_SEVERITY_PRESETS["illumination_shift"][severity]
    rng = np.random.default_rng(
        derive_sample_seed(seed, sample_key, "illumination_shift", severity)
    )
    if illumination_mode == "overexposure":
        direction = "overexposure"
    elif illumination_mode == "underexposure":
        direction = "underexposure"
    else:
        direction = "overexposure" if float(rng.random()) < 0.5 else "underexposure"

    arr = np.asarray(rgb, dtype=np.float32)
    if direction == "overexposure":
        gain = float(preset["over_gain"])
        bias = float(preset["over_bias"])
        shifted = np.clip(arr * gain + bias, 0.0, 255.0).astype(np.uint8)
    else:
        gain = float(preset["under_gain"])
        bias = 0.0
        shifted = np.clip(arr * gain, 0.0, 255.0).astype(np.uint8)

    return Image.fromarray(shifted, mode="RGB"), {
        "degradation": "illumination_shift",
        "severity": int(severity),
        "applied_to": "image",
        "direction": direction,
        "gain": gain,
        "bias": bias,
    }


def degrade_image(
    image: Image.Image,
    degradation: str,
    severity: int = 2,
    seed: int = 42,
    sample_key: Union[str, int] = 0,
    illumination_mode: str = "mixed",
    occlusion_fill: str = "black",
) -> Image.Image:
    """Convenience wrapper returning only the deterministically degraded ``PIL.Image``."""
    out_img, _ = apply_image_degradation(
        image=image,
        degradation=degradation,
        severity=severity,
        seed=seed,
        sample_key=sample_key,
        illumination_mode=illumination_mode,
        occlusion_fill=occlusion_fill,
    )
    return out_img


def apply_sensor_degradation(
    sensor: np.ndarray,
    degradation: str,
    severity: int = 2,
    seed: int = 42,
    sample_key: Union[str, int] = 0,
    dropout_channels: Optional[Sequence[Union[int, str]]] = None,
    sensor_features: Sequence[str] = SENSOR_FEATURES,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply a deterministic sensor degradation to a standardized ``(5, T)`` float32 array.

    Args:
        sensor: Standardized sensor array of shape ``(C=5, T)`` (Train-only ``StandardScaler``).
        degradation: One of ``"clean"``, ``"sensor_noise"``, ``"channel_dropout"``,
            ``"sensor_full_dropout"`` (image-only degradation names pass sensor through unchanged).
        severity: Degradation strength in ``{1, 2, 3}`` (or ``0`` for ``"clean"``).
        seed: Base deterministic seed (default ``42``).
        sample_key: Unique sample identifier for order-independent reproducibility.
        dropout_channels: Optional explicit channel indices/names to zero-mask when
            ``degradation="channel_dropout"``. If ``None``, deterministically samples
            ``k = severity`` channels per sample.
        sensor_features: Ordered sensor feature names (default 5 SMT channels).

    Returns:
        ``(degraded_sensor_float32, metadata_dict)``
    """
    validate_degradation_params(
        degradation=degradation,
        severity=severity,
        dropout_channels=dropout_channels,
    )
    arr = np.asarray(sensor, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(
            f"센서 배열은 2D (C, T) shape이어야 합니다. 받은 shape: {arr.shape}"
        )

    out = arr.copy()
    if degradation == "clean" or degradation not in SENSOR_DEGRADATIONS:
        return out, {"degradation": degradation, "severity": int(severity), "applied_to": "none"}

    num_channels = out.shape[0]
    rng = np.random.default_rng(
        derive_sample_seed(seed, sample_key, degradation, severity)
    )

    if degradation == "sensor_noise":
        sigma = float(DEGRADATION_SEVERITY_PRESETS["sensor_noise"][severity]["sigma"])
        noise = rng.normal(loc=0.0, scale=sigma, size=out.shape).astype(np.float32)
        out = out + noise
        return out, {
            "degradation": "sensor_noise",
            "severity": int(severity),
            "applied_to": "sensor",
            "sigma": sigma,
        }

    if degradation == "channel_dropout":
        explicit = resolve_channel_indices(dropout_channels, sensor_features=sensor_features)
        if explicit is not None and len(explicit) > 0:
            dropped = list(explicit)
        else:
            n_drop = min(
                int(DEGRADATION_SEVERITY_PRESETS["channel_dropout"][severity]["num_channels"]),
                num_channels,
            )
            chosen = rng.choice(num_channels, size=n_drop, replace=False)
            dropped = sorted(int(c) for c in chosen)

        out[dropped, :] = 0.0
        dropped_names = [
            sensor_features[c] if c < len(sensor_features) else f"ch_{c}" for c in dropped
        ]
        return out, {
            "degradation": "channel_dropout",
            "severity": int(severity),
            "applied_to": "sensor",
            "dropped_indices": dropped,
            "dropped_features": dropped_names,
        }

    # sensor_full_dropout: complete 0-Masking across all channels and timesteps
    out[:, :] = 0.0
    return out, {
        "degradation": "sensor_full_dropout",
        "severity": int(severity),
        "applied_to": "sensor",
        "dropped_indices": list(range(num_channels)),
        "dropped_features": list(sensor_features[:num_channels]),
    }


def degrade_sensor(
    sensor: np.ndarray,
    degradation: str,
    severity: int = 2,
    seed: int = 42,
    sample_key: Union[str, int] = 0,
    dropout_channels: Optional[Sequence[Union[int, str]]] = None,
    sensor_features: Sequence[str] = SENSOR_FEATURES,
) -> np.ndarray:
    """Convenience wrapper returning only the deterministically degraded ``(C, T)`` array."""
    out_arr, _ = apply_sensor_degradation(
        sensor=sensor,
        degradation=degradation,
        severity=severity,
        seed=seed,
        sample_key=sample_key,
        dropout_channels=dropout_channels,
        sensor_features=sensor_features,
    )
    return out_arr


# =====================================================================
# Sealed Test Set Loader & Degraded PyTorch Dataset
# =====================================================================
def load_sealed_test_records(
    data_dir: Union[str, Path],
    sensor_features: Sequence[str] = SENSOR_FEATURES,
    sensor_seq_len: int = DEFAULT_SENSOR_SEQ_LEN,
    max_workers: int = 8,
    strict_full_counts: bool = False,
    show_progress: bool = True,
) -> List[Dict[str, Any]]:
    """Load ONLY the sealed independent Test set (original ``Validation`` folder) without leakage.

    Never reads ``Training`` when a dedicated ``Validation`` subdirectory exists, never fits
    any scaler on Test, deduplicates by canonical ID, sorts deterministically, and asserts
    0 duplicate IDs.
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"데이터 경로가 존재하지 않습니다: {data_path}")

    # Fast path: scan only Validation/ subdirectory if present directly under data_dir
    val_subdir = data_path / "Validation"
    scan_root = val_subdir if val_subdir.is_dir() else data_path

    all_images, all_jsons = _discover_files(scan_root)
    if len(all_images) == 0 or len(all_jsons) == 0:
        raise RuntimeError(
            f"봉인 Test(Validation) 이미지({len(all_images)}장) 또는 JSON({len(all_jsons)}개)이 "
            f"부족합니다. 경로를 확인하세요: {scan_root}"
        )

    exact_image_map: Dict[str, str] = {}
    norm_image_map: Dict[str, str] = {}
    for img_path in all_images:
        stem = Path(img_path).stem
        norm_id = normalize_sample_id(stem)
        exact_image_map.setdefault(stem, img_path)
        norm_image_map.setdefault(norm_id, img_path)

    def _worker(jp: str) -> Optional[Dict[str, Any]]:
        return parse_single_json(
            json_path=jp,
            exact_image_map=exact_image_map,
            norm_image_map=norm_image_map,
            sensor_features=sensor_features,
            sensor_seq_len=sensor_seq_len,
        )

    raw_records: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        iterator = executor.map(_worker, all_jsons)
        if show_progress:
            iterator = tqdm(iterator, total=len(all_jsons), desc="봉인 Test JSON 파싱")
        for res in iterator:
            if res is not None and res["phase"] == "Validation":
                raw_records.append(res)

    # Deduplicate by canonical ID & enforce deterministic ordering
    seen_ids = set()
    test_records: List[Dict[str, Any]] = []
    for rec in raw_records:
        if rec["id"] not in seen_ids:
            seen_ids.add(rec["id"])
            test_records.append(rec)

    test_records.sort(key=lambda r: r["id"])

    test_ids = [r["id"] for r in test_records]
    assert len(set(test_ids)) == len(test_ids), (
        f"봉인 Test 셋 내부 중복 ID 발견: {len(test_ids) - len(set(test_ids))}건"
    )
    if len(test_records) == 0:
        raise RuntimeError(
            f"봉인 Test(Validation) 레코드를 찾지 못했습니다. 경로를 확인하세요: {data_path}"
        )

    if strict_full_counts:
        expected = EXPECTED_FULL_COUNTS["test"]
        assert len(test_records) == expected, (
            f"Expected sealed Test={expected}, got {len(test_records)}"
        )

    return test_records


class DegradedSMTTestDataset(Dataset):
    """Deterministic Harsh-Environment PyTorch Dataset for the Sealed Independent Test Set.

    Applies Train-only sensor normalization and sample-keyed deterministic degradations
    without ever applying stochastic training augmentations.

    Args:
        records: Sealed test records (``phase == "Validation"``).
        sensor_mean: Train-only ``StandardScaler`` mean of shape ``(5,)``.
        sensor_std: Train-only ``StandardScaler`` std of shape ``(5,)``.
        degradation: One of ``"clean"``, ``"gaussian_blur"``, ``"illumination_shift"``,
            ``"occlusion"``, ``"sensor_noise"``, ``"channel_dropout"``, ``"sensor_full_dropout"``.
        severity: Strength in ``{1, 2, 3}`` (``0`` for ``"clean"``).
        seed: Deterministic benchmark seed (default ``42``).
        task: ``"binary"`` or ``"multiclass"``.
        class_map_path: Path to ``configs/class_map.json`` (if ``task="multiclass"``).
        class_map: Pre-loaded class map dictionary.
        image_size: Square model input resolution (default ``224``).
        illumination_mode: ``"mixed"`` (default), ``"overexposure"``, or ``"underexposure"``.
        dropout_channels: Optional explicit channel indices/names for ``"channel_dropout"``.
        occlusion_fill: Patch fill mode for ``"occlusion"`` (``"black"`` or ``"mean"``).
        imagenet_mean: RGB normalization mean.
        imagenet_std: RGB normalization std.
        sensor_features: Sensor channel names (length 5).
        return_index: If ``True``, returns ``(img, sensor, label, idx)`` for safe
            sample-level alignment during FN/FP error analysis.
    """

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        sensor_mean: np.ndarray,
        sensor_std: np.ndarray,
        degradation: str = "clean",
        severity: int = 0,
        seed: int = 42,
        task: str = "binary",
        class_map_path: Optional[Union[str, Path]] = None,
        class_map: Optional[Dict[str, Any]] = None,
        image_size: int = 224,
        illumination_mode: str = "mixed",
        dropout_channels: Optional[Sequence[Union[int, str]]] = None,
        occlusion_fill: str = "black",
        imagenet_mean: Sequence[float] = DEFAULT_IMAGENET_MEAN,
        imagenet_std: Sequence[float] = DEFAULT_IMAGENET_STD,
        sensor_features: Sequence[str] = SENSOR_FEATURES,
        return_index: bool = False,
    ) -> None:
        if task not in VALID_TASKS:
            raise ValueError(f"지원하지 않는 task입니다: '{task}'. 허용 값: {VALID_TASKS}")

        self.spec = DegradationSpec(
            name=degradation,
            severity=int(severity),
            seed=int(seed),
            illumination_mode=illumination_mode,
            dropout_channels=resolve_channel_indices(
                dropout_channels, sensor_features=sensor_features
            ),
            occlusion_fill=occlusion_fill,
        )
        self.records: List[Dict[str, Any]] = list(records)
        self.sensor_mean = np.asarray(sensor_mean, dtype=np.float32).reshape(-1, 1)
        self.sensor_std = np.asarray(sensor_std, dtype=np.float32).reshape(-1, 1)
        self.sensor_features = tuple(sensor_features)
        self.task = task
        self.image_size = int(image_size)
        self.return_index = bool(return_index)

        if self.sensor_mean.shape[0] != 5 or self.sensor_std.shape[0] != 5:
            raise ValueError(
                f"센서 스케일러는 5개 채널이어야 합니다. "
                f"받은 shape: mean={self.sensor_mean.shape}, std={self.sensor_std.shape}"
            )

        self.class_map: Optional[Dict[str, Any]] = None
        self.cat_id_to_idx: Dict[int, int] = {}
        self.num_classes: int = 2

        if self.task == "multiclass":
            if class_map is not None:
                loaded_map = class_map
            elif class_map_path is not None:
                loaded_map = load_class_map(class_map_path)
            else:
                raise ValueError(
                    "task='multiclass' 사용 시 class_map_path 또는 class_map이 필요합니다."
                )
            self.class_map = loaded_map
            self.cat_id_to_idx = {
                int(raw_cid): int(idx)
                for raw_cid, idx in loaded_map["category_id_to_idx"].items()
            }
            self.num_classes = int(loaded_map.get("num_classes", len(self.cat_id_to_idx)))

        self.resize_op = transforms.Resize((self.image_size, self.image_size))
        self.to_tensor_and_norm = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=list(imagenet_mean), std=list(imagenet_std)),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def _resolve_label(self, rec: Dict[str, Any]) -> int:
        if self.task == "binary":
            return int(rec.get("binary_label", rec["label"]))
        rep_cat_id = resolve_representative_category_id(rec.get("annotations", []))
        if rep_cat_id is None or rep_cat_id not in self.cat_id_to_idx:
            raise KeyError(
                f"샘플 '{rec.get('id')}'의 대표 category_id={rep_cat_id}를 class_map에서 찾을 수 없습니다."
            )
        return self.cat_id_to_idx[rep_cat_id]

    def get_degraded_pil_image(self, idx: int) -> Tuple[Image.Image, Dict[str, Any]]:
        """Load, resize, and deterministically degrade the RGB image at ``idx``."""
        rec = self.records[idx]
        sample_key = rec.get("id", idx)
        with Image.open(rec["image"]) as raw_img:
            resized = self.resize_op(raw_img.convert("RGB"))
        return apply_image_degradation(
            image=resized,
            degradation=self.spec.name,
            severity=self.spec.severity,
            seed=self.spec.seed,
            sample_key=sample_key,
            illumination_mode=self.spec.illumination_mode,
            occlusion_fill=self.spec.occlusion_fill,
        )

    def get_degraded_sensor(self, idx: int) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Standardize (Train-only) and deterministically degrade the ``(5, T)`` sensor array."""
        rec = self.records[idx]
        sample_key = rec.get("id", idx)
        sensor_raw = np.asarray(rec["sensor"], dtype=np.float32)
        if sensor_raw.ndim != 2 or sensor_raw.shape[0] != 5:
            raise ValueError(
                f"센서 데이터는 (5, T) shape이어야 합니다. 샘플 '{rec.get('id')}': {sensor_raw.shape}"
            )
        sensor_norm = (sensor_raw - self.sensor_mean) / self.sensor_std
        return apply_sensor_degradation(
            sensor=sensor_norm,
            degradation=self.spec.name,
            severity=self.spec.severity,
            seed=self.spec.seed,
            sample_key=sample_key,
            dropout_channels=self.spec.dropout_channels,
            sensor_features=self.sensor_features,
        )

    def __getitem__(self, idx: int) -> Tuple[Any, ...]:
        rec = self.records[idx]
        degraded_pil, _ = self.get_degraded_pil_image(idx)
        img_tensor = self.to_tensor_and_norm(degraded_pil)

        sensor_deg, _ = self.get_degraded_sensor(idx)
        sensor_tensor = torch.from_numpy(np.ascontiguousarray(sensor_deg, dtype=np.float32))

        label_tensor = torch.tensor(self._resolve_label(rec), dtype=torch.long)
        if self.return_index:
            return img_tensor, sensor_tensor, label_tensor, idx
        return img_tensor, sensor_tensor, label_tensor


def build_benchmark_suite(
    degradations: Sequence[str] = ALL_DEGRADATIONS,
    severities: Sequence[int] = VALID_SEVERITIES,
    seed: int = 42,
    include_clean: bool = True,
    illumination_mode: str = "mixed",
    dropout_channels: Optional[Sequence[Union[int, str]]] = None,
    occlusion_fill: str = "black",
) -> List[DegradationSpec]:
    """Build an ordered list of ``DegradationSpec`` conditions for comprehensive evaluation.

    Note:
        ``sensor_full_dropout`` applies 100% 5/5 channel zero-masking regardless of severity,
        so it is scheduled once at ``max(severities)`` to avoid duplicate identical rows in
        benchmark summary tables.
    """
    specs: List[DegradationSpec] = []
    if include_clean:
        specs.append(DegradationSpec(name="clean", severity=0, seed=seed))

    resolved_channels = resolve_channel_indices(dropout_channels)
    sev_list = sorted({int(s) for s in severities})
    if not sev_list:
        raise ValueError("severities 리스트는 최소 1개 이상의 강도(1, 2, 3)를 포함해야 합니다.")

    for deg in degradations:
        if deg == "clean":
            continue
        if deg == "sensor_full_dropout":
            specs.append(
                DegradationSpec(
                    name="sensor_full_dropout",
                    severity=sev_list[-1],
                    seed=seed,
                )
            )
            continue
        for sev in sev_list:
            specs.append(
                DegradationSpec(
                    name=deg,
                    severity=sev,
                    seed=seed,
                    illumination_mode=illumination_mode,
                    dropout_channels=resolved_channels if deg == "channel_dropout" else None,
                    occlusion_fill=occlusion_fill,
                )
            )
    return specs


# =====================================================================
# CLI Interface (Reproducible Paper Benchmark Inspection & Preview)
# =====================================================================
def _create_synthetic_validation_dir(root: Path, n_samples: int = 8) -> Tuple[Path, np.ndarray, np.ndarray]:
    """Synthesize a tiny Validation directory for standalone ``--dry_run`` CLI checks."""
    rng = np.random.default_rng(42)
    img_dir = root / "Validation" / "01.원천데이터"
    lbl_dir = root / "Validation" / "02.라벨링데이터"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    categories = [
        {"id": 1, "name": "정상_미납"},
        {"id": 17, "name": "불량_미납"},
    ]
    for i in range(n_samples):
        is_def = i % 2 == 1
        stem = f"PR_{'DEF' if is_def else 'NOR'}_NB_B_20250902-155347_{i + 1:05d}"
        img_path = img_dir / f"{stem}.jpg"
        json_path = lbl_dir / f"{stem}.json"
        arr = rng.integers(30, 225, size=(64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(img_path, format="JPEG")
        seq = [
            {
                "timestamp": f"2025-09-02 15:53:{47 + t:02d}",
                "temperature": round(24.0 + 0.2 * i + 0.1 * t, 4),
                "humidity": round(52.0 + 0.1 * i + 0.1 * t, 4),
                "vibration": round(0.30 + 0.02 * int(is_def) + 0.005 * t, 4),
                "acceleration": round(0.02 + 0.002 * int(is_def) + 0.001 * t, 4),
                "noise": round(68.0 + 0.5 * int(is_def) + 0.2 * t, 4),
                "defect_detected": int(is_def),
            }
            for t in range(DEFAULT_SENSOR_SEQ_LEN)
        ]
        payload = {
            "categories": categories,
            "images": [{"id": 1, "width": 64, "height": 64, "file_name": img_path.name}],
            "annotations": [{"id": 1, "category_id": 17 if is_def else 1, "area": 100.0, "bbox": [4, 4, 10, 10]}],
            "sensor_data": [{"image_id": 1, "sensor_sequence": seq}],
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    mean = np.array([24.5, 52.5, 0.31, 0.021, 68.5], dtype=np.float32)
    std = np.array([0.8, 0.6, 0.02, 0.003, 0.7], dtype=np.float32)
    return root, mean, std


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproducible Harsh-Environment Degradation Benchmark Module (Sealed Test Set)"
    )
    parser.add_argument("--data_dir", type=str, default="data/smt_data", help="데이터셋 루트 경로")
    parser.add_argument(
        "--scaler_stats",
        type=str,
        default=None,
        help="Train 전용 scaler_stats.json 경로 (미지정 시 표준화 단위 mean=0, std=1 사용 경고)",
    )
    parser.add_argument(
        "--degradation",
        type=str,
        choices=list(VALID_DEGRADATION_NAMES),
        default="gaussian_blur",
        help="열화 시나리오 유형",
    )
    parser.add_argument(
        "--severity",
        type=int,
        choices=[1, 2, 3],
        default=2,
        help="열화 강도 (1: 약함, 2: 중간, 3: 강함)",
    )
    parser.add_argument("--seed", type=int, default=42, help="결정론적 재현 시드 (기본: 42)")
    parser.add_argument(
        "--illumination_mode",
        type=str,
        choices=list(VALID_ILLUMINATION_MODES),
        default="mixed",
        help="illumination_shift 방향 모드 (기본: mixed)",
    )
    parser.add_argument(
        "--occlusion_fill",
        type=str,
        choices=list(VALID_OCCLUSION_FILLS),
        default="black",
        help="occlusion 패치 채우기 방식 (black: 검은색 패치, mean: 이미지 평균값 패치, 기본: black)",
    )
    parser.add_argument(
        "--dropout_channels",
        type=str,
        nargs="+",
        default=None,
        help="channel_dropout 시 고정 결측시킬 채널명 또는 인덱스 (예: vibration noise)",
    )
    parser.add_argument("--image_size", type=int, default=224, help="리사이즈 이미지 해상도 (기본: 224)")
    parser.add_argument("--parse_workers", type=int, default=8, help="JSON 파싱 스레드 수")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/degradation_benchmark",
        help="재현 매니페스트 및 프리뷰 저장 경로",
    )
    parser.add_argument(
        "--num_preview",
        type=int,
        default=0,
        help="논문 그림용 열화 샘플 프리뷰 이미지 저장 개수 (기본: 0)",
    )
    parser.add_argument(
        "--strict_full_counts",
        action="store_true",
        help="봉인 Test 5,135건 엄격 검증 활성화",
    )
    parser.add_argument(
        "--list_presets",
        action="store_true",
        help="열화 유형 및 강도별 파라미터 프리셋 표 출력 후 종료",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="합성 Test 데이터로 결정론적 재현성 및 매니페스트 생성 검증",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)

    if args.list_presets:
        print(json.dumps(DEGRADATION_SEVERITY_PRESETS, indent=2, ensure_ascii=False))
        return DEGRADATION_SEVERITY_PRESETS

    severity = 0 if args.degradation == "clean" else int(args.severity)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tmp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
    try:
        data_path = Path(args.data_dir)
        if args.dry_run and not data_path.exists():
            tmp_ctx = tempfile.TemporaryDirectory(prefix="smt_deg_dryrun_")
            data_path, default_mean, default_std = _create_synthetic_validation_dir(
                Path(tmp_ctx.name) / "smt_data"
            )
        else:
            default_mean = np.zeros(5, dtype=np.float32)
            default_std = np.ones(5, dtype=np.float32)

        if args.scaler_stats and os.path.exists(args.scaler_stats):
            sensor_mean, sensor_std, _ = load_scaler_stats(args.scaler_stats)
        else:
            sensor_mean, sensor_std = default_mean, default_std

        test_records = load_sealed_test_records(
            data_dir=data_path,
            max_workers=int(args.parse_workers),
            strict_full_counts=bool(args.strict_full_counts) and not args.dry_run,
            show_progress=not args.dry_run,
        )

        ds = DegradedSMTTestDataset(
            records=test_records,
            sensor_mean=sensor_mean,
            sensor_std=sensor_std,
            degradation=args.degradation,
            severity=severity,
            seed=int(args.seed),
            image_size=int(args.image_size),
            illumination_mode=args.illumination_mode,
            dropout_channels=args.dropout_channels,
            occlusion_fill=args.occlusion_fill,
        )

        # Determinism self-check on first sample
        img_a, sen_a, lbl_a = ds[0]
        img_b, sen_b, lbl_b = ds[0]
        assert torch.equal(img_a, img_b), "이미지 열화 결정론성 검증 실패!"
        assert torch.equal(sen_a, sen_b), "센서 열화 결정론성 검증 실패!"
        assert int(lbl_a) == int(lbl_b)

        preview_files: List[str] = []
        n_prev = min(int(args.num_preview), len(ds))
        for i in range(n_prev):
            deg_pil, _ = ds.get_degraded_pil_image(i)
            fname = f"{ds.spec.condition_id}_{test_records[i]['id']}.png"
            fpath = out_dir / fname
            deg_pil.save(fpath)
            preview_files.append(str(fpath))

        manifest = {
            "spec": ds.spec.to_dict(),
            "num_test_samples": len(test_records),
            "deterministic_verified": True,
            "sample0_image_shape": list(img_a.shape),
            "sample0_sensor_shape": list(sen_a.shape),
            "preview_files": preview_files,
        }
        manifest_path = out_dir / f"degradation_manifest_{ds.spec.condition_id}.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

        print(
            f"[DEGRADATION] condition={ds.spec.condition_id} | seed={args.seed} | "
            f"test_samples={len(test_records)} | deterministic=PASS | manifest={manifest_path}"
        )
        return manifest
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
