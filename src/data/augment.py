"""SMT Domain-Specific Online Stochastic Data Augmentation Module.

Strictly follows ``GEMINI.md`` Section 2:
- Applied ONLINE and STOCHASTICALLY per sample to the **Train** split ONLY when ``--use_aug`` is enabled.
- Val / Test splits ALWAYS receive deterministic preprocessing (Resize + Normalize, no sensor perturbation).

Allowed augmentations (O):
- Image:
  * RandomHorizontalFlip (p=0.5)
  * RandomVerticalFlip (p=0.5)
  * RandomRightAngleRotation (0 / 90 / 180 / 270 degrees, lossless transpose)
  * Mild brightness & contrast ColorJitter (±10%, saturation=0.0, hue=0.0)
- Sensor ``(5, T)``:
  * Additive Gaussian noise (sigma=0.02)
  * Channel-wise amplitude scaling (±5%, Uniform[0.95, 1.05], preserves temporal causality)

Forbidden augmentations (X — NEVER included):
- Hue / Saturation distortion
- Excessive random cropping (RandomCrop / RandomResizedCrop)
- Time-axis shuffling (Time Shuffle)
"""

from __future__ import annotations

import argparse
import random
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from torchvision import transforms

DEFAULT_IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
DEFAULT_IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# GEMINI.md 허용 한계 상수
MAX_ALLOWED_BRIGHTNESS: float = 0.1
MAX_ALLOWED_CONTRAST: float = 0.1


class RandomRightAngleRotation:
    """Lossless 0°/90°/180°/270° right-angle rotation preserving PCB orthogonal symmetry."""

    ANGLES: Tuple[int, ...] = (0, 90, 180, 270)

    def __call__(self, img: Image.Image) -> Image.Image:
        angle = random.choice(self.ANGLES)
        if angle == 90:
            return img.transpose(Image.Transpose.ROTATE_90)
        if angle == 180:
            return img.transpose(Image.Transpose.ROTATE_180)
        if angle == 270:
            return img.transpose(Image.Transpose.ROTATE_270)
        return img

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(angles={self.ANGLES})"


class SMTSensorAugment:
    """SMT domain-specific online stochastic augmentation for standardized sensor tensors ``(C=5, T)``.

    Preserves strict temporal ordering (NO Time Shuffle).
    Applies:
      1. Additive Gaussian noise: ``N(0, noise_std^2)`` (default ``sigma=0.02``)
      2. Per-channel amplitude scaling: ``Uniform(scale_min, scale_max)`` (default ``[0.95, 1.05]``)
    """

    def __init__(
        self,
        enabled: bool = True,
        noise_p: float = 0.5,
        noise_std: float = 0.02,
        scale_p: float = 0.5,
        scale_min: float = 0.95,
        scale_max: float = 1.05,
    ) -> None:
        if noise_std < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std}")
        if not (0.0 < scale_min <= scale_max):
            raise ValueError(
                f"Invalid amplitude scale range: [{scale_min}, {scale_max}]"
            )
        self.enabled = bool(enabled)
        self.noise_p = float(noise_p)
        self.noise_std = float(noise_std)
        self.scale_p = float(scale_p)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)

    def __call__(self, sensor: np.ndarray) -> np.ndarray:
        """Apply online stochastic augmentation to a ``(C, T)`` float32 sensor array."""
        out = np.asarray(sensor, dtype=np.float32)
        if not self.enabled:
            return out.copy()

        out = out.copy()
        if random.random() < self.noise_p and self.noise_std > 0.0:
            noise = np.random.normal(0.0, self.noise_std, size=out.shape).astype(np.float32)
            out = out + noise

        if random.random() < self.scale_p:
            # Shape (C, 1): scales each physical sensor channel uniformly across all timesteps T
            # so temporal causality and relative wave shapes remain intact.
            scale = np.random.uniform(
                self.scale_min, self.scale_max, size=(out.shape[0], 1)
            ).astype(np.float32)
            out = out * scale

        return out

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(enabled={self.enabled}, "
            f"noise_p={self.noise_p}, noise_std={self.noise_std}, "
            f"scale_p={self.scale_p}, scale_range=({self.scale_min}, {self.scale_max}))"
        )


def build_image_transform(
    image_size: int = 224,
    is_train: bool = False,
    use_aug: bool = False,
    aug_config: Optional[Dict[str, Any]] = None,
    mean: Sequence[float] = DEFAULT_IMAGENET_MEAN,
    std: Sequence[float] = DEFAULT_IMAGENET_STD,
) -> transforms.Compose:
    """Build SMT domain-safe Torchvision image transform pipeline.

    Augmentation is active ONLY when ``is_train=True`` AND ``use_aug=True``.
    """
    cfg = aug_config or {}
    apply_aug = bool(is_train and use_aug)

    ops = [transforms.Resize((image_size, image_size))]

    if apply_aug:
        hflip_p = float(cfg.get("hflip_p", 0.5))
        vflip_p = float(cfg.get("vflip_p", 0.5))
        right_angle_rot = bool(cfg.get("right_angle_rot", True))
        color_jitter_p = float(cfg.get("color_jitter_p", 0.5))
        brightness = float(cfg.get("brightness", 0.1))
        contrast = float(cfg.get("contrast", 0.1))

        # GEMINI.md Section 2 가드레일: 미세 밝기/대비 ±10% 이내, Hue/Saturation 금지
        if brightness > MAX_ALLOWED_BRIGHTNESS or contrast > MAX_ALLOWED_CONTRAST:
            raise ValueError(
                f"GEMINI.md 위반: brightness({brightness})와 contrast({contrast})는 "
                f"최대 ±{int(MAX_ALLOWED_BRIGHTNESS * 100)}% 이내여야 합니다."
            )

        if hflip_p > 0.0:
            ops.append(transforms.RandomHorizontalFlip(p=hflip_p))
        if vflip_p > 0.0:
            ops.append(transforms.RandomVerticalFlip(p=vflip_p))
        if right_angle_rot:
            ops.append(RandomRightAngleRotation())
        if color_jitter_p > 0.0 and (brightness > 0.0 or contrast > 0.0):
            ops.append(
                transforms.RandomApply(
                    [
                        transforms.ColorJitter(
                            brightness=brightness,
                            contrast=contrast,
                            saturation=0.0,
                            hue=0.0,
                        )
                    ],
                    p=color_jitter_p,
                )
            )

    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )
    return transforms.Compose(ops)


def build_sensor_transform(
    is_train: bool = False,
    use_aug: bool = False,
    aug_config: Optional[Dict[str, Any]] = None,
) -> SMTSensorAugment:
    """Build SMT domain-safe sensor augmentation callable.

    Augmentation is active ONLY when ``is_train=True`` AND ``use_aug=True``.
    """
    cfg = aug_config or {}
    apply_aug = bool(is_train and use_aug)
    return SMTSensorAugment(
        enabled=apply_aug,
        noise_p=float(cfg.get("sensor_noise_p", 0.5)),
        noise_std=float(cfg.get("sensor_noise_std", 0.02)),
        scale_p=float(cfg.get("sensor_scale_p", 0.5)),
        scale_min=float(cfg.get("sensor_scale_min", 0.95)),
        scale_max=float(cfg.get("sensor_scale_max", 1.05)),
    )


def add_augmentation_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register standardized ``--use_aug`` CLI flag to toggle online SMT augmentation."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--use_aug",
        dest="use_aug",
        action="store_true",
        help="Train 셋에 SMT 도메인 특화 온라인 증강 활성화",
    )
    group.add_argument(
        "--no_use_aug",
        dest="use_aug",
        action="store_false",
        help="데이터 증강 비활성화 (기본값)",
    )
    parser.set_defaults(use_aug=False)
    return parser
