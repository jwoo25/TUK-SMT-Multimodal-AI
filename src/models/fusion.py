"""Multimodal Fusion Architectures for SMT PCB Defect Diagnosis.

Supports 4 unified ``--fusion_mode`` configurations:
- ``vision_only``: Vision control group (256-d -> Classifier)
- ``sensor_only``: Sensor control group (128-d -> Classifier)
- ``concat``: Static concatenation baseline (384-d -> Dropout 0.3 -> Classifier)
- ``gated``: Confidence-Aware Gated Fusion — computes per-modality confidence gates
  ``g_v, g_s in (0, 1)`` from vision and sensor embeddings, performs gated weighted
  concatenation, and returns ``(logits, {"g_v": g_v, "g_s": g_s})`` for inference & XAI.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

from src.models.encoders import (
    SensorEncoder,
    VisionEncoder,
)

SUPPORTED_FUSION_MODES: Tuple[str, ...] = (
    "vision_only",
    "sensor_only",
    "concat",
    "gated",
)

ModelOutput = Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]


class ConfidenceGatedFusion(nn.Module):
    """Confidence-Aware Gated Fusion for Vision (256-d) and Sensor (128-d) embeddings.

    Computes scalar confidence gates ``g_v, g_s in (0, 1)`` independently from each modality's
    embedding so that degraded/noisy modalities can be dynamically attenuated per sample:

        ``g_v = sigmoid(MLP_v(v_feat))``   # shape (B, 1)
        ``g_s = sigmoid(MLP_s(s_feat))``   # shape (B, 1)
        ``fused = concat([g_v * v_feat, g_s * s_feat], dim=1)``  # shape (B, 384)
    """

    def __init__(self, vision_dim: int = 256, sensor_dim: int = 128) -> None:
        super().__init__()
        self.vision_dim = int(vision_dim)
        self.sensor_dim = int(sensor_dim)
        self.out_dim = self.vision_dim + self.sensor_dim

        v_hidden = max(self.vision_dim // 4, 16)
        s_hidden = max(self.sensor_dim // 4, 16)

        self.vision_gate = nn.Sequential(
            nn.Linear(self.vision_dim, v_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(v_hidden, 1),
            nn.Sigmoid(),
        )
        self.sensor_gate = nn.Sequential(
            nn.Linear(self.sensor_dim, s_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(s_hidden, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        v_feat: torch.Tensor,
        s_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        g_v = self.vision_gate(v_feat)  # (B, 1) in (0, 1)
        g_s = self.sensor_gate(s_feat)  # (B, 1) in (0, 1)
        fused = torch.cat([g_v * v_feat, g_s * s_feat], dim=1)  # (B, vision_dim + sensor_dim)
        return fused, {"g_v": g_v, "g_s": g_s}


def _build_classifier_head(
    in_dim: int,
    num_classes: int,
    hidden_dim: int = 128,
    dropout: float = 0.3,
    input_dropout: bool = False,
) -> nn.Sequential:
    """Build a classification MLP head with LayerNorm (safe for any batch size B >= 1)."""
    layers = []
    if input_dropout and dropout > 0.0:
        layers.append(nn.Dropout(p=dropout))
    layers.extend(
        [
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        ]
    )
    return nn.Sequential(*layers)


class SMTMultimodalClassifier(nn.Module):
    """Unified SMT Multimodal Classification Model supporting all 4 ``fusion_mode`` variants.

    Args:
        vision_backbone: Vision encoder backbone name (used unless ``fusion_mode='sensor_only'``).
        sensor_backbone: Sensor encoder backbone name (used unless ``fusion_mode='vision_only'``).
        fusion_mode: One of ``vision_only``, ``sensor_only``, ``concat``, ``gated``.
        num_classes: Number of target classes (``2`` for binary, ``C`` for multiclass).
        vision_out_dim: Vision embedding dimension (default ``256``).
        sensor_out_dim: Sensor embedding dimension (default ``128``).
        sensor_in_channels: Number of sensor channels (default ``5``).
        classifier_hidden_dim: Hidden units in classifier head (default ``128``).
        dropout: Dropout probability in fusion/classifier layers (default ``0.3``).
        sensor_dropout: Dropout probability inside Bi-LSTM / Transformer sensor encoder (default ``0.2``).
        pretrained: Whether to load pretrained weights for VisionEncoder (set ``False`` for ``--dry_run``).
        use_timm: Whether to build VisionEncoder via ``timm`` instead of ``torchvision``.
        allow_offline_fallback: Auto-fallback to ``pretrained=False`` if weight download fails.
    """

    def __init__(
        self,
        vision_backbone: str = "resnet50",
        sensor_backbone: str = "1d_cnn",
        fusion_mode: str = "gated",
        num_classes: int = 2,
        vision_out_dim: int = 256,
        sensor_out_dim: int = 128,
        sensor_in_channels: int = 5,
        classifier_hidden_dim: int = 128,
        dropout: float = 0.3,
        sensor_dropout: float = 0.2,
        pretrained: bool = True,
        use_timm: bool = False,
        allow_offline_fallback: bool = True,
    ) -> None:
        super().__init__()
        mode = str(fusion_mode).strip().lower()
        if mode not in SUPPORTED_FUSION_MODES:
            raise ValueError(
                f"지원하지 않는 fusion_mode입니다: '{fusion_mode}'. "
                f"허용 값: {SUPPORTED_FUSION_MODES}"
            )
        if int(num_classes) < 2:
            raise ValueError(f"num_classes는 2 이상이어야 합니다. 받은 값: {num_classes}")

        self.fusion_mode = mode
        self.num_classes = int(num_classes)
        self.vision_out_dim = int(vision_out_dim)
        self.sensor_out_dim = int(sensor_out_dim)
        self.dropout = float(dropout)

        self.vision_encoder: Optional[VisionEncoder] = None
        self.sensor_encoder: Optional[SensorEncoder] = None
        self.gated_fusion: Optional[ConfidenceGatedFusion] = None

        if self.fusion_mode in ("vision_only", "concat", "gated"):
            self.vision_encoder = VisionEncoder(
                backbone=vision_backbone,
                out_dim=self.vision_out_dim,
                pretrained=pretrained,
                use_timm=use_timm,
                allow_offline_fallback=allow_offline_fallback,
            )

        if self.fusion_mode in ("sensor_only", "concat", "gated"):
            self.sensor_encoder = SensorEncoder(
                backbone=sensor_backbone,
                in_channels=sensor_in_channels,
                out_dim=self.sensor_out_dim,
                dropout=sensor_dropout,
            )

        if self.fusion_mode == "vision_only":
            self.classifier = _build_classifier_head(
                in_dim=self.vision_out_dim,
                num_classes=self.num_classes,
                hidden_dim=classifier_hidden_dim,
                dropout=self.dropout,
                input_dropout=False,
            )
        elif self.fusion_mode == "sensor_only":
            self.classifier = _build_classifier_head(
                in_dim=self.sensor_out_dim,
                num_classes=self.num_classes,
                hidden_dim=classifier_hidden_dim,
                dropout=self.dropout,
                input_dropout=False,
            )
        elif self.fusion_mode == "concat":
            self.classifier = _build_classifier_head(
                in_dim=self.vision_out_dim + self.sensor_out_dim,
                num_classes=self.num_classes,
                hidden_dim=classifier_hidden_dim,
                dropout=self.dropout,
                input_dropout=True,
            )
        else:  # gated
            self.gated_fusion = ConfidenceGatedFusion(
                vision_dim=self.vision_out_dim,
                sensor_dim=self.sensor_out_dim,
            )
            self.classifier = _build_classifier_head(
                in_dim=self.gated_fusion.out_dim,
                num_classes=self.num_classes,
                hidden_dim=classifier_hidden_dim,
                dropout=self.dropout,
                input_dropout=True,
            )

    def forward(
        self,
        img: Optional[torch.Tensor] = None,
        sensor: Optional[torch.Tensor] = None,
        sensor_mask: Optional[torch.Tensor] = None,
    ) -> ModelOutput:
        """Run forward pass according to ``self.fusion_mode``.

        Returns:
            - ``vision_only`` / ``sensor_only`` / ``concat``: ``logits`` of shape ``(B, num_classes)``
            - ``gated``: ``(logits, {"g_v": g_v, "g_s": g_s})`` where ``g_v, g_s`` have shape ``(B, 1)``
        """
        if self.fusion_mode == "vision_only":
            if img is None:
                raise ValueError("fusion_mode='vision_only'에서는 img 텐서가 필수입니다.")
            assert self.vision_encoder is not None
            v_feat = self.vision_encoder(img)
            return self.classifier(v_feat)

        if self.fusion_mode == "sensor_only":
            if sensor is None:
                raise ValueError("fusion_mode='sensor_only'에서는 sensor 텐서가 필수입니다.")
            assert self.sensor_encoder is not None
            s_feat = self.sensor_encoder(sensor, mask=sensor_mask)
            return self.classifier(s_feat)

        if img is None or sensor is None:
            raise ValueError(
                f"fusion_mode='{self.fusion_mode}'에서는 img와 sensor 텐서가 모두 필요합니다."
            )

        assert self.vision_encoder is not None and self.sensor_encoder is not None
        v_feat = self.vision_encoder(img)
        s_feat = self.sensor_encoder(sensor, mask=sensor_mask)

        if self.fusion_mode == "concat":
            fused = torch.cat([v_feat, s_feat], dim=1)
            return self.classifier(fused)

        # fusion_mode == "gated"
        assert self.gated_fusion is not None
        fused, gates = self.gated_fusion(v_feat, s_feat)
        logits = self.classifier(fused)
        return logits, gates


# Backward-compatible alias matching notebook naming
SMTMultimodalModel = SMTMultimodalClassifier


def unpack_model_output(
    output: ModelOutput,
) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
    """Uniformly unpack model forward output into ``(logits, gates_or_none)``."""
    if isinstance(output, tuple):
        logits, gates = output
        return logits, gates
    return output, None


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return ``(total_params, trainable_params)`` for a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def count_parameters_millions(model: nn.Module) -> float:
    """Return total parameter count in millions (M)."""
    total, _ = count_parameters(model)
    return total / 1e6


def build_multimodal_model(
    vision_backbone: str = "resnet50",
    sensor_backbone: str = "1d_cnn",
    fusion_mode: str = "gated",
    num_classes: int = 2,
    vision_out_dim: int = 256,
    sensor_out_dim: int = 128,
    dropout: float = 0.3,
    pretrained: bool = True,
    use_timm: bool = False,
    allow_offline_fallback: bool = True,
) -> SMTMultimodalClassifier:
    """Factory helper to build ``SMTMultimodalClassifier`` from config/CLI arguments."""
    return SMTMultimodalClassifier(
        vision_backbone=vision_backbone,
        sensor_backbone=sensor_backbone,
        fusion_mode=fusion_mode,
        num_classes=num_classes,
        vision_out_dim=vision_out_dim,
        sensor_out_dim=sensor_out_dim,
        dropout=dropout,
        pretrained=pretrained,
        use_timm=use_timm,
        allow_offline_fallback=allow_offline_fallback,
    )
