"""Vision and Sensor Encoder Modules for SMT Multimodal Defect Diagnosis.

Provides unified-dimension feature extractors for:
- **VisionEncoder** (output dim ``256``):
  Supports ``resnet50``, ``efficientnet_b0``, ``convnext_tiny``, and ``mobilenet_v3_small``
  via either ``torchvision`` (default) or ``timm``, with offline ``pretrained=False``
  support and graceful fallback for ``--dry_run`` / offline environments.
- **SensorEncoder** (input ``(B, 5, T)``, output dim ``128``):
  Supports ``1d_cnn``, ``bi_lstm``, and ``transformer`` with Adaptive Pooling and
  optional sequence masking so variable time-series lengths ``T >= 1`` work seamlessly.
"""

from __future__ import annotations

import math
import warnings
from typing import Optional, Tuple
from urllib.error import URLError

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torchvision import models as tv_models

SUPPORTED_VISION_BACKBONES: Tuple[str, ...] = (
    "resnet50",
    "efficientnet_b0",
    "convnext_tiny",
    "mobilenet_v3_small",
)

SUPPORTED_SENSOR_BACKBONES: Tuple[str, ...] = (
    "1d_cnn",
    "bi_lstm",
    "transformer",
)

_SENSOR_BACKBONE_ALIASES = {
    "1d_cnn": "1d_cnn",
    "1dcnn": "1d_cnn",
    "cnn": "1d_cnn",
    "bi_lstm": "bi_lstm",
    "bilstm": "bi_lstm",
    "transformer": "transformer",
}

_TIMM_MODEL_MAP = {
    "resnet50": "resnet50",
    "efficientnet_b0": "efficientnet_b0",
    "convnext_tiny": "convnext_tiny",
    "mobilenet_v3_small": "mobilenetv3_small_100",
}


def normalize_sensor_backbone_name(name: str) -> str:
    """Normalize sensor backbone name aliases (e.g. ``bilstm`` -> ``bi_lstm``)."""
    key = str(name).strip().lower()
    if key in _SENSOR_BACKBONE_ALIASES:
        return _SENSOR_BACKBONE_ALIASES[key]
    raise ValueError(
        f"지원하지 않는 Sensor 백본입니다: '{name}'. "
        f"허용 값: {SUPPORTED_SENSOR_BACKBONES}"
    )


def _build_torchvision_backbone(
    backbone: str,
    pretrained: bool,
    allow_offline_fallback: bool = True,
) -> Tuple[nn.Module, int]:
    """Build a torchvision vision backbone with its final classifier replaced by ``nn.Identity``."""
    registry = {
        "resnet50": (tv_models.resnet50, tv_models.ResNet50_Weights.DEFAULT),
        "efficientnet_b0": (tv_models.efficientnet_b0, tv_models.EfficientNet_B0_Weights.DEFAULT),
        "convnext_tiny": (tv_models.convnext_tiny, tv_models.ConvNeXt_Tiny_Weights.DEFAULT),
        "mobilenet_v3_small": (
            tv_models.mobilenet_v3_small,
            tv_models.MobileNet_V3_Small_Weights.DEFAULT,
        ),
    }
    builder, default_weights = registry[backbone]

    if pretrained:
        try:
            net = builder(weights=default_weights)
        except (URLError, OSError, ConnectionError, TimeoutError, RuntimeError) as exc:
            if not allow_offline_fallback:
                raise
            warnings.warn(
                f"[VisionEncoder] '{backbone}' pretrained 가중치 다운로드 실패({exc}). "
                "pretrained=False(랜덤 초기화)로 자동 폴백합니다.",
                RuntimeWarning,
                stacklevel=3,
            )
            net = builder(weights=None)
    else:
        net = builder(weights=None)

    if backbone == "resnet50":
        in_features = int(net.fc.in_features)
        net.fc = nn.Identity()
    else:
        # efficientnet_b0, convnext_tiny, mobilenet_v3_small all end with classifier[-1] = Linear(...)
        # Replacing only classifier[-1] preserves ConvNeXt's LayerNorm2d+Flatten and MobileNetV3's expansion layer.
        in_features = int(net.classifier[-1].in_features)
        net.classifier[-1] = nn.Identity()

    return net, in_features


def _build_timm_backbone(
    backbone: str,
    pretrained: bool,
    allow_offline_fallback: bool = True,
) -> Tuple[nn.Module, int]:
    """Build a ``timm`` vision backbone returning pooled feature vectors (``num_classes=0``)."""
    try:
        import timm  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "use_timm=True 사용을 위해 'timm' 패키지가 필요합니다. "
            "설치하거나 use_timm=False(torchvision 기본 백엔드)를 사용하세요."
        ) from exc

    timm_name = _TIMM_MODEL_MAP[backbone]
    if pretrained:
        try:
            net = timm.create_model(timm_name, pretrained=True, num_classes=0)
        except Exception as exc:
            if not allow_offline_fallback:
                raise
            warnings.warn(
                f"[VisionEncoder/timm] '{timm_name}' pretrained 가중치 로드 실패({exc}). "
                "pretrained=False(랜덤 초기화)로 자동 폴백합니다.",
                RuntimeWarning,
                stacklevel=3,
            )
            net = timm.create_model(timm_name, pretrained=False, num_classes=0)
    else:
        net = timm.create_model(timm_name, pretrained=False, num_classes=0)

    in_features = int(net.num_features)
    return net, in_features


class VisionEncoder(nn.Module):
    """Unified Vision Feature Extractor mapping RGB PCB images ``(B, 3, H, W)`` to ``(B, out_dim)``.

    Args:
        backbone: One of ``resnet50``, ``efficientnet_b0``, ``convnext_tiny``, ``mobilenet_v3_small``.
        out_dim: Unified output embedding dimension (default ``256``).
        pretrained: Whether to load ImageNet pretrained weights. Set ``False`` in ``--dry_run`` mode
            to guarantee zero network requests.
        use_timm: If ``True``, use ``timm.create_model`` instead of ``torchvision.models``.
        allow_offline_fallback: If ``True`` and ``pretrained=True`` fails due to offline/network
            errors, automatically fall back to ``pretrained=False`` with a warning.
    """

    def __init__(
        self,
        backbone: str = "resnet50",
        out_dim: int = 256,
        pretrained: bool = True,
        use_timm: bool = False,
        allow_offline_fallback: bool = True,
    ) -> None:
        super().__init__()
        backbone_key = str(backbone).strip().lower()
        if backbone_key not in SUPPORTED_VISION_BACKBONES:
            raise ValueError(
                f"지원하지 않는 Vision 백본입니다: '{backbone}'. "
                f"허용 값: {SUPPORTED_VISION_BACKBONES}"
            )

        self.backbone_name = backbone_key
        self.out_dim = int(out_dim)
        self.pretrained = bool(pretrained)
        self.use_timm = bool(use_timm)

        if self.use_timm:
            self.backbone_net, in_features = _build_timm_backbone(
                backbone=self.backbone_name,
                pretrained=self.pretrained,
                allow_offline_fallback=allow_offline_fallback,
            )
        else:
            self.backbone_net, in_features = _build_torchvision_backbone(
                backbone=self.backbone_name,
                pretrained=self.pretrained,
                allow_offline_fallback=allow_offline_fallback,
            )

        self.in_features = in_features
        self.proj = nn.Sequential(
            nn.Linear(in_features, self.out_dim),
            nn.LayerNorm(self.out_dim),
            nn.ReLU(inplace=True),
        )

    def get_target_layer(self) -> nn.Module:
        """Return the last convolutional/feature stage for Grad-CAM / XAI hooks."""
        if not self.use_timm:
            if self.backbone_name == "resnet50":
                return self.backbone_net.layer4[-1]
            return self.backbone_net.features[-1]
        if hasattr(self.backbone_net, "layer4"):
            return self.backbone_net.layer4[-1]
        if hasattr(self.backbone_net, "stages"):
            return self.backbone_net.stages[-1]
        if hasattr(self.backbone_net, "blocks"):
            return self.backbone_net.blocks[-1]
        return self.backbone_net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                f"VisionEncoder 입력은 4D 텐서 (B, C, H, W)여야 합니다. 받은 shape: {tuple(x.shape)}"
            )
        feat = self.backbone_net(x)
        if feat.ndim > 2:
            feat = feat.flatten(1)
        return self.proj(feat)


def _sinusoidal_positional_encoding(
    seq_len: int,
    d_model: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Generate dynamic sinusoidal positional encoding of shape ``(1, seq_len, d_model)``."""
    position = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(seq_len, d_model, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    if d_model > 1:
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
    return pe.unsqueeze(0).to(dtype=dtype)


def _masked_mean_pool(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    dim: int,
) -> torch.Tensor:
    """Compute mean over ``dim``, optionally restricting to ``mask == True`` positions."""
    if mask is None:
        return x.mean(dim=dim)
    valid = mask.to(device=x.device, dtype=x.dtype)
    if dim == 1:
        # x: (B, T, D), valid: (B, T) -> (B, T, 1)
        valid_exp = valid.unsqueeze(-1)
    elif dim == 2:
        # x: (B, C, T), valid: (B, T) -> (B, 1, T)
        valid_exp = valid.unsqueeze(1)
    else:
        raise ValueError(f"Unsupported pooling dim={dim}")
    denom = valid_exp.sum(dim=dim).clamp(min=1.0)
    return (x * valid_exp).sum(dim=dim) / denom


def _masked_max_pool(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    dim: int,
) -> torch.Tensor:
    """Compute max over ``dim``, optionally ignoring ``mask == False`` positions."""
    if mask is None:
        return x.max(dim=dim).values
    valid = mask.to(device=x.device, dtype=torch.bool)
    if dim == 1:
        valid_exp = valid.unsqueeze(-1)
    elif dim == 2:
        valid_exp = valid.unsqueeze(1)
    else:
        raise ValueError(f"Unsupported pooling dim={dim}")
    # Guard against rows where all timesteps are masked
    has_any = valid_exp.any(dim=dim, keepdim=True)
    neg_fill = torch.finfo(x.dtype).min if x.is_floating_point() else -1e9
    masked = x.masked_fill(~valid_exp, neg_fill)
    pooled = masked.max(dim=dim).values
    return torch.where(has_any.squeeze(dim), pooled, torch.zeros_like(pooled))


class SensorEncoder(nn.Module):
    """Unified Time-Series Sensor Feature Extractor mapping ``(B, 5, T)`` to ``(B, out_dim)``.

    Handles arbitrary/variable sequence lengths ``T >= 1`` via Adaptive Pooling (``1d_cnn``)
    and sequence-length-agnostic temporal pooling + optional sequence masking (``bi_lstm``,
    ``transformer``, and ``1d_cnn``).

    Args:
        backbone: One of ``1d_cnn``, ``bi_lstm``, ``transformer``.
        in_channels: Number of sensor channels (default ``5``: temp, humidity, vib, acc, noise).
        out_dim: Unified output embedding dimension (default ``128``).
        dropout: Dropout rate used in Bi-LSTM / Transformer layers (default ``0.2``).
    """

    def __init__(
        self,
        backbone: str = "1d_cnn",
        in_channels: int = 5,
        out_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone_name = normalize_sensor_backbone_name(backbone)
        self.in_channels = int(in_channels)
        self.out_dim = int(out_dim)
        self.dropout = float(dropout)

        if self.backbone_name == "1d_cnn":
            # GroupNorm guarantees safe operation for any batch size B>=1 and sequence length T>=1.
            self.conv = nn.Sequential(
                nn.Conv1d(self.in_channels, 64, kernel_size=3, padding=1),
                nn.GroupNorm(num_groups=8, num_channels=64),
                nn.ReLU(inplace=True),
                nn.Conv1d(64, 128, kernel_size=3, padding=1),
                nn.GroupNorm(num_groups=8, num_channels=128),
                nn.ReLU(inplace=True),
            )
            self.avg_pool = nn.AdaptiveAvgPool1d(1)
            self.max_pool = nn.AdaptiveMaxPool1d(1)
            self.proj = nn.Sequential(
                nn.Linear(256, self.out_dim),
                nn.LayerNorm(self.out_dim),
                nn.ReLU(inplace=True),
            )
        elif self.backbone_name == "bi_lstm":
            hidden_size = 64
            self.lstm = nn.LSTM(
                input_size=self.in_channels,
                hidden_size=hidden_size,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=self.dropout,
            )
            self.proj = nn.Sequential(
                nn.Linear(hidden_size * 2, self.out_dim),
                nn.LayerNorm(self.out_dim),
                nn.ReLU(inplace=True),
            )
        elif self.backbone_name == "transformer":
            self.d_model = 64
            self.in_proj = nn.Linear(self.in_channels, self.d_model)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=self.d_model,
                nhead=4,
                dim_feedforward=128,
                dropout=self.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                enc_layer,
                num_layers=2,
                enable_nested_tensor=False,
            )
            self.proj = nn.Sequential(
                nn.Linear(self.d_model, self.out_dim),
                nn.LayerNorm(self.out_dim),
                nn.ReLU(inplace=True),
            )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode channels-first sensor sequence ``x`` of shape ``(B, 5, T)``.

        Args:
            x: Float tensor of shape ``(B, in_channels, T)`` with variable ``T >= 1``.
            mask: Optional boolean/binary tensor of shape ``(B, T)`` where ``True`` / ``1``
                denotes valid timesteps and ``False`` / ``0`` denotes padded timesteps.

        Returns:
            Float tensor of shape ``(B, out_dim)`` (default ``(B, 128)``).
        """
        if x.ndim != 3 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"SensorEncoder 입력은 (B, {self.in_channels}, T) shape이어야 합니다. "
                f"받은 shape: {tuple(x.shape)}"
            )
        if x.shape[2] < 1:
            raise ValueError(f"시계열 길이 T는 1 이상이어야 합니다. 받은 T={x.shape[2]}")

        if mask is not None and (mask.ndim != 2 or mask.shape != (x.shape[0], x.shape[2])):
            raise ValueError(
                f"mask는 (B, T)={tuple((x.shape[0], x.shape[2]))} shape이어야 합니다. "
                f"받은 shape: {tuple(mask.shape)}"
            )

        if self.backbone_name == "1d_cnn":
            h = self.conv(x)  # (B, 128, T)
            if mask is None:
                pooled_avg = self.avg_pool(h).squeeze(-1)
                pooled_max = self.max_pool(h).squeeze(-1)
            else:
                pooled_avg = _masked_mean_pool(h, mask, dim=2)
                pooled_max = _masked_max_pool(h, mask, dim=2)
            fused = torch.cat([pooled_avg, pooled_max], dim=1)  # (B, 256)
            return self.proj(fused)

        # Sequence-first layout (B, T, C) for recurrent & attention encoders
        x_seq = x.transpose(1, 2).contiguous()  # (B, T, 5)
        seq_len = x_seq.shape[1]

        if self.backbone_name == "bi_lstm":
            if mask is not None:
                valid_mask = mask.to(device=x.device, dtype=torch.bool)
                lengths = valid_mask.sum(dim=1).clamp(min=1).cpu()
                packed = pack_padded_sequence(
                    x_seq,
                    lengths,
                    batch_first=True,
                    enforce_sorted=False,
                )
                packed_out, _ = self.lstm(packed)
                out, _ = pad_packed_sequence(
                    packed_out,
                    batch_first=True,
                    total_length=seq_len,
                )
                pooled = _masked_mean_pool(out, valid_mask, dim=1)
            else:
                out, _ = self.lstm(x_seq)  # (B, T, 128)
                pooled = out.mean(dim=1)
            return self.proj(pooled)

        # Transformer encoder with dynamic sinusoidal positional encoding & padding mask
        pe = _sinusoidal_positional_encoding(seq_len, self.d_model, x.device, x.dtype)
        h = self.in_proj(x_seq) + pe  # (B, T, d_model)
        if mask is not None:
            valid_mask = mask.to(device=x.device, dtype=torch.bool)
            # Ensure at least one unmasked token per row to prevent all-masked attention NaN
            safe_valid = valid_mask.clone()
            all_masked = ~safe_valid.any(dim=1)
            if all_masked.any():
                safe_valid[all_masked, 0] = True
            h = self.encoder(h, src_key_padding_mask=~safe_valid)
            pooled = _masked_mean_pool(h, valid_mask, dim=1)
        else:
            h = self.encoder(h)
            pooled = h.mean(dim=1)
        return self.proj(pooled)
