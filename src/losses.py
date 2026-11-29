"""Loss Functions for SMT Multimodal Defect Diagnosis (Binary & Multi-class).

Supports:
- ``--loss ce``: Standard ``nn.CrossEntropyLoss`` (with optional class weights / label smoothing)
- ``--loss focal``: Binary & Multi-class unified ``FocalLoss`` (Lin et al., 2017) with
  default ``gamma=2.0`` and flexible class-imbalance ``alpha`` weighting (scalar for binary
  positive-class weighting, or per-class sequence/tensor of length ``num_classes``).
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SUPPORTED_LOSSES: Tuple[str, ...] = ("ce", "focal")

AlphaType = Optional[Union[float, int, Sequence[float], np.ndarray, torch.Tensor]]


class FocalLoss(nn.Module):
    """Unified Focal Loss supporting both Binary (C=2) and Multi-class (C>=2) logits.

    Formula:
        ``FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)``

    where ``p_t = softmax(logits)[target]``. When ``gamma=0.0`` and ``alpha=None``, this
    reduces identically to ``nn.CrossEntropyLoss``.

    Args:
        gamma: Focusing parameter ``>= 0`` (default ``2.0``). Higher values down-weight
            easy/well-classified examples and focus gradients on hard/rare defect cases.
        alpha: Optional class-imbalance weight:
            - ``None``: no class reweighting
            - ``float`` in ``(0, 1)`` for binary (``C == 2``): applies ``alpha`` to positive
              class (label ``1``, Defect) and ``1 - alpha`` to negative class (label ``0``, Normal)
            - ``float`` otherwise: uniform multiplicative scalar
            - ``Sequence[float]`` / ``Tensor`` of length ``C``: per-class weight ``alpha[target]``
        reduction: ``"mean"`` (default), ``"sum"``, or ``"none"``.
        ignore_index: Target class index to ignore (default ``-100``).
        label_smoothing: Optional label smoothing factor in ``[0.0, 1.0)`` (default ``0.0``).
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: AlphaType = None,
        reduction: str = "mean",
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError(f"gamma는 0 이상이어야 합니다. 받은 값: {gamma}")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"지원하지 않는 reduction입니다: '{reduction}'. 허용 값: mean, sum, none")
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError(f"label_smoothing은 [0.0, 1.0) 범위여야 합니다. 받은 값: {label_smoothing}")

        self.gamma = float(gamma)
        self.reduction = reduction
        self.ignore_index = int(ignore_index)
        self.label_smoothing = float(label_smoothing)

        self.alpha_scalar: Optional[float] = None
        self.register_buffer("alpha_vector", None)

        if alpha is not None:
            if isinstance(alpha, (int, float)):
                if float(alpha) <= 0.0:
                    raise ValueError(f"alpha 스칼라는 양수여야 합니다. 받은 값: {alpha}")
                self.alpha_scalar = float(alpha)
            else:
                alpha_tensor = torch.as_tensor(alpha, dtype=torch.float32).flatten()
                if alpha_tensor.numel() == 0:
                    raise ValueError("alpha 시퀀스가 비어 있습니다.")
                if (alpha_tensor < 0.0).any():
                    raise ValueError("alpha 가중치는 음수일 수 없습니다.")
                self.register_buffer("alpha_vector", alpha_tensor)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute Focal Loss from raw class logits ``(B, C)`` and integer labels ``(B,)``."""
        if logits.ndim != 2:
            raise ValueError(
                f"FocalLoss logits는 2D 텐서 (B, C)여야 합니다. 받은 shape: {tuple(logits.shape)}"
            )
        if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
            raise ValueError(
                f"targets는 (B,)={logits.shape[0]} shape이어야 합니다. 받은 shape: {tuple(targets.shape)}"
            )

        targets = targets.long()
        num_classes = logits.shape[1]

        if self.ignore_index is not None:
            valid_mask = targets != self.ignore_index
            if not valid_mask.all():
                logits = logits[valid_mask]
                targets = targets[valid_mask]
                if logits.numel() == 0:
                    zero = logits.sum() * 0.0
                    return zero if self.reduction != "none" else logits.new_zeros((0,))

        # Compute log-probabilities in float32 for numerical stability under AMP
        logits_fp32 = logits.float()
        log_probs = F.log_softmax(logits_fp32, dim=-1)
        log_pt = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        max_pt = 1.0 - 1e-7 if self.gamma > 0.0 else 1.0
        pt = log_pt.exp().clamp(min=1e-7, max=max_pt)

        if self.label_smoothing > 0.0:
            ce_loss = F.cross_entropy(
                logits_fp32,
                targets,
                reduction="none",
                label_smoothing=self.label_smoothing,
            )
        else:
            ce_loss = -log_pt

        modulating_factor = (1.0 - pt).pow(self.gamma)
        loss = modulating_factor * ce_loss

        if self.alpha_scalar is not None:
            if num_classes == 2 and 0.0 < self.alpha_scalar < 1.0:
                pos_w = torch.full_like(pt, self.alpha_scalar)
                neg_w = torch.full_like(pt, 1.0 - self.alpha_scalar)
                alpha_t = torch.where(targets == 1, pos_w, neg_w)
            else:
                alpha_t = torch.full_like(pt, self.alpha_scalar)
            loss = alpha_t * loss
        elif self.alpha_vector is not None:
            if self.alpha_vector.numel() != num_classes:
                raise ValueError(
                    f"alpha 길이({self.alpha_vector.numel()})가 num_classes({num_classes})와 일치하지 않습니다."
                )
            alpha_vec = self.alpha_vector.to(device=logits_fp32.device, dtype=logits_fp32.dtype)
            alpha_t = alpha_vec.gather(dim=0, index=targets)
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def compute_class_alpha(
    labels: Sequence[int],
    num_classes: int,
    power: float = 1.0,
) -> List[float]:
    """Compute Train-only balanced inverse-frequency class weights normalized to mean 1.0.

    Must ONLY be called with Train split labels to prevent validation/test leakage.
    """
    if num_classes < 2:
        raise ValueError(f"num_classes는 2 이상이어야 합니다. 받은 값: {num_classes}")
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    present = counts > 0
    if not present.any():
        return [1.0] * num_classes

    weights = np.zeros(num_classes, dtype=np.float64)
    total = float(counts.sum())
    weights[present] = (total / (float(present.sum()) * counts[present])) ** float(power)
    mean_present = float(weights[present].mean())
    if mean_present > 0.0:
        weights[present] /= mean_present
    # Assign neutral weight 1.0 to any unobserved class in tiny dry-run splits
    weights[~present] = 1.0
    return [float(w) for w in weights]


def build_loss(
    loss_name: str = "ce",
    num_classes: int = 2,
    gamma: float = 2.0,
    alpha: AlphaType = None,
    label_smoothing: float = 0.0,
) -> nn.Module:
    """Factory helper to build CrossEntropyLoss (``ce``) or FocalLoss (``focal``)."""
    key = str(loss_name).strip().lower()
    if key not in SUPPORTED_LOSSES:
        raise ValueError(
            f"지원하지 않는 loss입니다: '{loss_name}'. 허용 값: {SUPPORTED_LOSSES}"
        )

    if key == "ce":
        weight_tensor: Optional[torch.Tensor] = None
        if alpha is not None and not isinstance(alpha, (int, float)):
            weight_tensor = torch.as_tensor(alpha, dtype=torch.float32).flatten()
            if weight_tensor.numel() != num_classes:
                raise ValueError(
                    f"CE class weight 길이({weight_tensor.numel()})가 num_classes({num_classes})와 일치하지 않습니다."
                )
        return nn.CrossEntropyLoss(
            weight=weight_tensor,
            label_smoothing=float(label_smoothing),
        )

    return FocalLoss(
        gamma=gamma,
        alpha=alpha,
        reduction="mean",
        label_smoothing=label_smoothing,
    )
