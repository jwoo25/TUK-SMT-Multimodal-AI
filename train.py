"""Unified Multimodal Training & Evaluation Pipeline for TUK-SMT-Multimodal-AI.

Strictly adheres to ``GEMINI.md`` rules:
- Zero data leakage: Train-only ``StandardScaler`` (re-fit after ``--train_ratio`` subsampling),
  zero duplicate/overlapping ID assertions, and sealed independent Test set evaluated ONCE
  after training completes using the Validation-selected best checkpoint.
- Unified CLI + YAML (``configs/default.yaml``) control for:
  * ``--task {binary,multiclass}``
  * ``--vision_backbone {resnet50,efficientnet_b0,convnext_tiny,mobilenet_v3_small}``
  * ``--sensor_backbone {1d_cnn,bi_lstm,transformer}``
  * ``--fusion_mode {vision_only,sensor_only,concat,gated}``
  * ``--loss {ce,focal}``
  * ``--use_aug`` / ``--no_use_aug``
  * ``--train_ratio`` (default ``1.0``; supports ``0.05``, ``0.10``, ``0.25`` stratified few-shot)
- Optimizer & Schedule: ``AdamW(lr=3e-4, weight_decay=1e-4)``, ``CosineAnnealingLR``, and AMP.
- Automatic standard artifact export to ``outputs/<exp_name>/``:
  ``config.yaml``, ``scaler_stats.json``, ``history.csv``, ``best_model.pt``,
  ``confusion_matrix.png``, ``eval_report.json``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # Headless backend safe for Linux/CI environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from src.data.dataset import (
    VALID_TASKS,
    create_dataloaders,
    load_class_map,
    resolve_representative_category_id,
)
from src.data.indexing import (
    DEFAULT_SENSOR_SEQ_LEN,
    SENSOR_FEATURES,
    DataSplitBundle,
    fit_sensor_scaler,
    is_defect_category,
    is_defect_category_name,
    load_and_split_metadata,
    load_yaml_config,
    save_scaler_stats,
    seed_everything,
    verify_no_leakage,
)
from src.data.inspect_classes import inspect_class_distribution
from src.losses import SUPPORTED_LOSSES, build_loss, compute_class_alpha
from src.models.encoders import (
    SUPPORTED_SENSOR_BACKBONES,
    SUPPORTED_VISION_BACKBONES,
    normalize_sensor_backbone_name,
)
from src.models.fusion import (
    SUPPORTED_FUSION_MODES,
    build_multimodal_model,
    count_parameters,
    unpack_model_output,
)


# =====================================================================
# AMP Compatibility Helpers (PyTorch 1.13 ~ 2.x)
# =====================================================================
def _create_grad_scaler(device: torch.device, enabled: bool) -> Any:
    use_amp = bool(enabled and device.type == "cuda")
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def _autocast_context(device: torch.device, enabled: bool) -> Any:
    use_amp = bool(enabled and device.type == "cuda")
    if not use_amp:
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


# =====================================================================
# Label Extraction & Low-Resource Stratified Subsampling (--train_ratio)
# =====================================================================
def extract_record_labels(
    records: Sequence[Dict[str, Any]],
    task: str,
    class_map: Optional[Dict[str, Any]] = None,
) -> List[int]:
    """Extract integer target labels for a list of parsed records according to ``task``."""
    if task == "binary":
        return [int(r.get("binary_label", r["label"])) for r in records]

    if class_map is None or "category_id_to_idx" not in class_map:
        raise ValueError("multiclass 라벨 추출에는 유효한 class_map이 필요합니다.")
    cid_to_idx = {int(k): int(v) for k, v in class_map["category_id_to_idx"].items()}
    labels: List[int] = []
    for rec in records:
        rep_cid = resolve_representative_category_id(rec.get("annotations", []))
        if rep_cid is None or rep_cid not in cid_to_idx:
            raise KeyError(
                f"샘플 '{rec.get('id')}'의 대표 category_id={rep_cid}를 class_map에서 찾을 수 없습니다."
            )
        labels.append(cid_to_idx[rep_cid])
    return labels


def stratified_subsample_records(
    train_records: Sequence[Dict[str, Any]],
    train_ratio: float,
    task: str = "binary",
    class_map: Optional[Dict[str, Any]] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Stratified few-shot subsampling strictly on the Train split.

    Preserves class proportions for low-resource experiments (e.g. ``0.05``, ``0.10``, ``0.25``)
    while leaving Val and sealed Test splits completely untouched.
    """
    ratio = float(train_ratio)
    if not (0.0 < ratio <= 1.0):
        raise ValueError(f"train_ratio는 (0.0, 1.0] 범위여야 합니다. 받은 값: {train_ratio}")

    records_list = list(train_records)
    n_total = len(records_list)
    if n_total == 0:
        raise ValueError("train_records가 비어 있어 서브샘플링할 수 없습니다.")
    if ratio >= 1.0 or n_total == 1:
        return records_list

    n_keep = max(1, int(round(n_total * ratio)))
    if n_keep >= n_total:
        return records_list

    labels = extract_record_labels(records_list, task=task, class_map=class_map)
    unique_classes, counts = np.unique(labels, return_counts=True)
    n_classes = len(unique_classes)
    n_drop = n_total - n_keep

    can_sklearn_stratify = (
        n_classes >= 2
        and int(counts.min()) >= 2
        and n_keep >= n_classes
        and n_drop >= n_classes
    )
    if can_sklearn_stratify:
        subsampled, _ = train_test_split(
            records_list,
            train_size=n_keep,
            random_state=seed,
            stratify=labels,
        )
        return list(subsampled)

    # Graceful deterministic fallback when tiny synthetic splits have rare classes (<2 samples)
    rng = np.random.default_rng(seed)
    by_class: Dict[int, List[int]] = {int(c): [] for c in unique_classes}
    for idx, lbl in enumerate(labels):
        by_class[int(lbl)].append(idx)
    for idxs in by_class.values():
        rng.shuffle(idxs)

    selected: List[int] = []
    # Allocate proportionally per class, guaranteeing >=1 when n_keep >= n_classes
    raw_alloc = {
        int(c): (len(idxs) / n_total) * n_keep for c, idxs in by_class.items()
    }
    alloc = {c: int(np.floor(val)) for c, val in raw_alloc.items()}
    if n_keep >= n_classes:
        for c in alloc:
            if alloc[c] == 0 and len(by_class[c]) > 0:
                alloc[c] = 1
        # Trim overflow if floor+1 exceeded n_keep
        while sum(alloc.values()) > n_keep:
            candidates = [c for c, k in alloc.items() if k > 1]
            if not candidates:
                break
            c_max = max(candidates, key=lambda c: alloc[c])
            alloc[c_max] -= 1

    # Distribute remaining quota by largest fractional remainder
    remaining = n_keep - sum(alloc.values())
    if remaining > 0:
        order = sorted(
            by_class.keys(),
            key=lambda c: (raw_alloc[c] - alloc[c], len(by_class[c]) - alloc[c]),
            reverse=True,
        )
        for c in order:
            if remaining <= 0:
                break
            if alloc[c] < len(by_class[c]):
                alloc[c] += 1
                remaining -= 1

    for c, k in alloc.items():
        selected.extend(by_class[c][:k])

    selected.sort()
    return [records_list[i] for i in selected]


# =====================================================================
# Synthetic Dry-Run Dataset Generator (Offline Fallback when no data_dir)
# =====================================================================
def _create_dry_run_synthetic_dataset(
    root: Path,
    n_train_pool: int = 40,
    n_test: int = 10,
    seq_len: int = DEFAULT_SENSOR_SEQ_LEN,
) -> Path:
    """Create a tiny realistic synthetic AI-Hub SMT dataset for standalone ``--dry_run``."""
    rng = np.random.default_rng(42)
    categories = [
        {"id": 1, "name": "정상_미납"},
        {"id": 2, "name": "정상_납부족"},
        {"id": 17, "name": "불량_미납"},
        {"id": 18, "name": "불량_납부족"},
        {"id": 19, "name": "불량_납쇼트"},
    ]
    normal_cids = [1, 2]
    defect_cids = [17, 18, 19]

    def _write_split(phase: str, count: int) -> None:
        img_dir = root / phase / "01.원천데이터"
        lbl_dir = root / phase / "02.라벨링데이터"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        tag = "A" if phase == "Training" else "B"

        for i in range(count):
            is_defect = (i % 2 == 1)
            prefix = f"PR_{'DEF' if is_defect else 'NOR'}_NB_{tag}_20250902-155347"
            stem = f"{prefix}_{i + 1:05d}"
            img_path = img_dir / f"{stem}.jpg"
            json_path = lbl_dir / f"{stem}.json"

            arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(img_path, format="JPEG")

            cid = defect_cids[(i // 2) % len(defect_cids)] if is_defect else normal_cids[(i // 2) % len(normal_cids)]
            seq = []
            for t in range(seq_len):
                seq.append(
                    {
                        "timestamp": f"2025-09-02 15:53:{47 + t:02d}",
                        "temperature": round(24.0 + 0.3 * (i % 5) + 0.1 * t, 4),
                        "humidity": round(52.0 + 0.2 * (i % 5) + 0.1 * t, 4),
                        "vibration": round(0.30 + 0.02 * int(is_defect) + 0.005 * t, 4),
                        "acceleration": round(0.02 + 0.002 * int(is_defect) + 0.001 * t, 4),
                        "noise": round(68.0 + 0.5 * int(is_defect) + 0.2 * t, 4),
                        "defect_detected": int(is_defect),
                    }
                )
            payload = {
                "categories": categories,
                "images": [{"id": 1, "width": 64, "height": 64, "file_name": img_path.name}],
                "annotations": [{"id": 1, "category_id": cid, "area": 120.0, "bbox": [4, 4, 12, 10]}],
                "sensor_data": [{"image_id": 1, "sensor_sequence": seq}],
            }
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)

    _write_split("Training", n_train_pool)
    _write_split("Validation", n_test)
    return root


# =====================================================================
# Epoch Execution & Metrics Computation
# =====================================================================
def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    probs: np.ndarray,
    num_classes: int,
    task: str,
    class_names: Sequence[str],
) -> Dict[str, Any]:
    """Compute binary or multiclass metrics, confusion matrix, and per-class report."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    label_indices = list(range(num_classes))

    acc = float(accuracy_score(y_true_arr, y_pred_arr)) if len(y_true_arr) > 0 else 0.0
    if task == "binary" and num_classes == 2:
        precision = float(precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
        recall = float(recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
        primary_f1 = float(f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
        macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))
        try:
            roc_auc = float(roc_auc_score(y_true_arr, probs[:, 1]))
        except ValueError:
            roc_auc = 0.0
    else:
        precision = float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
        recall = float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
        macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))
        primary_f1 = macro_f1
        try:
            roc_auc = float(
                roc_auc_score(
                    y_true_arr,
                    probs,
                    multi_class="ovr",
                    average="macro",
                    labels=label_indices,
                )
            )
        except ValueError:
            roc_auc = 0.0

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=label_indices)
    per_class = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=label_indices,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": primary_f1,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
        "classification_report": per_class,
    }


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    task: str,
    class_names: Sequence[str],
    optimizer: Optional[torch.optim.Optimizer] = None,
    grad_scaler: Optional[Any] = None,
    use_amp: bool = False,
    desc: str = "",
    max_batches: Optional[int] = None,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Run one training or evaluation epoch with AMP support and optional gate tracking."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_samples = 0
    all_labels: List[int] = []
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []
    all_g_v: List[np.ndarray] = []
    all_g_s: List[np.ndarray] = []

    iterator: Any = loader
    if show_progress:
        iterator = tqdm(loader, desc=desc, leave=False)

    for batch_idx, (imgs, sensors, labels) in enumerate(iterator):
        if max_batches is not None and batch_idx >= max_batches:
            break

        imgs = imgs.to(device, non_blocking=True)
        sensors = sensors.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if is_train and optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with _autocast_context(device, enabled=use_amp):
                raw_out = model(imgs, sensors)
                logits, gates = unpack_model_output(raw_out)
                loss = criterion(logits, labels)

            if is_train and optimizer is not None:
                if grad_scaler is not None and use_amp and device.type == "cuda":
                    grad_scaler.scale(loss).backward()
                    grad_scaler.step(optimizer)
                    grad_scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        probs = torch.softmax(logits.detach().float(), dim=-1)
        preds = torch.argmax(probs, dim=-1)

        bsz = int(labels.shape[0])
        total_loss += float(loss.item()) * bsz
        total_samples += bsz
        all_labels.extend(labels.detach().cpu().tolist())
        all_preds.extend(preds.detach().cpu().tolist())
        all_probs.append(probs.cpu().numpy())

        if gates is not None:
            if "g_v" in gates:
                all_g_v.append(gates["g_v"].detach().float().cpu().numpy().reshape(-1))
            if "g_s" in gates:
                all_g_s.append(gates["g_s"].detach().float().cpu().numpy().reshape(-1))

        if show_progress and hasattr(iterator, "set_postfix"):
            iterator.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / max(total_samples, 1)
    probs_arr = (
        np.concatenate(all_probs, axis=0)
        if all_probs
        else np.zeros((0, num_classes), dtype=np.float32)
    )
    metrics = compute_classification_metrics(
        y_true=all_labels,
        y_pred=all_preds,
        probs=probs_arr,
        num_classes=num_classes,
        task=task,
        class_names=class_names,
    )

    gate_stats: Optional[Dict[str, float]] = None
    if all_g_v and all_g_s:
        gv = np.concatenate(all_g_v, axis=0)
        gs = np.concatenate(all_g_s, axis=0)
        gate_stats = {
            "g_v_mean": float(gv.mean()),
            "g_v_std": float(gv.std()),
            "g_s_mean": float(gs.mean()),
            "g_s_std": float(gs.std()),
        }

    return {
        "loss": avg_loss,
        **metrics,
        "gate_stats": gate_stats,
        "y_true": all_labels,
        "y_pred": all_preds,
    }


def _build_ascii_cm_labels(
    class_names: Sequence[str],
    class_map: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Build ASCII-safe English/ID labels for Matplotlib confusion matrix rendering.

    Prevents missing-glyph warnings on Linux/Colab default fonts (DejaVu Sans) when
    multiclass ``class_map.json`` contains Korean category names.
    """
    idx_to_cid = (class_map or {}).get("idx_to_category_id", {})
    defect_cids = {int(c) for c in (class_map or {}).get("defect_category_ids", [])}
    normal_cids = {int(c) for c in (class_map or {}).get("normal_category_ids", [])}

    labels: List[str] = []
    for idx, raw_name in enumerate(class_names):
        name = str(raw_name).strip()
        if name and name.isascii():
            labels.append(name if len(name) <= 18 else f"{name[:15]}...")
            continue

        raw_cid = idx_to_cid.get(str(idx))
        if raw_cid is not None:
            cid_int = int(raw_cid)
            if cid_int in normal_cids and cid_int not in defect_cids:
                tag = "NOR"
            elif cid_int in defect_cids:
                tag = "DEF"
            else:
                tag = "DEF" if is_defect_category(cid_int, name) else "NOR"
            labels.append(f"C{idx} ({tag}#{cid_int})")
        else:
            by_name = is_defect_category_name(name)
            if by_name is True:
                labels.append(f"Class {idx} (DEF)")
            elif by_name is False:
                labels.append(f"Class {idx} (NOR)")
            else:
                labels.append(f"Class {idx}")
    return labels


def save_confusion_matrix_plot(
    cm: Sequence[Sequence[int]],
    class_names: Sequence[str],
    save_path: str | Path,
    title: str = "Confusion Matrix",
    class_map: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save a readable ASCII-safe confusion matrix PNG using headless Matplotlib."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cm_arr = np.asarray(cm, dtype=np.int64)
    n_classes = cm_arr.shape[0]
    fig_size = max(5.0, min(14.0, 0.7 * n_classes + 3.5))

    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.88))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Guarantee ASCII-only tick labels & title for DejaVu Sans compatibility on Linux/Colab
    tick_labels = _build_ascii_cm_labels(class_names, class_map=class_map)
    safe_title = title if str(title).isascii() else str(title).encode("ascii", "ignore").decode("ascii").strip()
    if not safe_title:
        safe_title = "Confusion Matrix"

    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        title=safe_title,
        ylabel="Actual",
        xlabel="Predicted",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    thresh = cm_arr.max() / 2.0 if cm_arr.size > 0 else 0.0
    font_size = 10 if n_classes <= 6 else 7
    for i in range(n_classes):
        for j in range(n_classes):
            val = int(cm_arr[i, j])
            ax.text(
                j,
                i,
                f"{val}",
                ha="center",
                va="center",
                fontsize=font_size,
                color="white" if val > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


# =====================================================================
# Configuration Resolution & CLI Parser
# =====================================================================
def _parse_focal_alpha(raw_alpha: Any) -> Any:
    """Parse ``--focal_alpha`` / YAML ``loss.focal_alpha`` into None, 'auto', float, or list[float]."""
    if raw_alpha is None:
        return None
    if isinstance(raw_alpha, (list, tuple)):
        return [float(x) for x in raw_alpha]
    if isinstance(raw_alpha, (int, float)):
        return float(raw_alpha)
    text = str(raw_alpha).strip()
    if text == "" or text.lower() in ("none", "null"):
        return None
    if text.lower() == "auto":
        return "auto"
    if "," in text:
        return [float(tok.strip()) for tok in text.split(",") if tok.strip()]
    return float(text)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TUK-SMT-Multimodal-AI Unified Training & Evaluation Pipeline"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="YAML 기본 설정 파일 경로 (기본: configs/default.yaml)",
    )
    parser.add_argument("--exp_name", type=str, default=None, help="실험명 (outputs/<exp_name>/)")
    parser.add_argument("--data_dir", type=str, default=None, help="데이터셋 루트 경로")
    parser.add_argument("--output_dir", type=str, default=None, help="결과 저장 루트 디렉토리")
    parser.add_argument("--class_map_path", type=str, default=None, help="multiclass class_map.json 경로")

    # Task & Architecture
    parser.add_argument(
        "--task",
        type=str,
        choices=list(VALID_TASKS),
        default=None,
        help="분류 태스크: binary | multiclass",
    )
    parser.add_argument(
        "--vision_backbone",
        type=str,
        choices=list(SUPPORTED_VISION_BACKBONES),
        default=None,
        help="Vision 인코더 백본",
    )
    parser.add_argument(
        "--sensor_backbone",
        type=str,
        choices=list(SUPPORTED_SENSOR_BACKBONES),
        default=None,
        help="Sensor 인코더 백본",
    )
    parser.add_argument(
        "--fusion_mode",
        type=str,
        choices=list(SUPPORTED_FUSION_MODES),
        default=None,
        help="멀티모달 융합 모드: vision_only | sensor_only | concat | gated",
    )
    parser.add_argument(
        "--loss",
        type=str,
        choices=list(SUPPORTED_LOSSES),
        default=None,
        help="손실 함수: ce | focal",
    )
    parser.add_argument("--focal_gamma", type=float, default=None, help="Focal Loss gamma (기본: 2.0)")
    parser.add_argument(
        "--focal_alpha",
        type=str,
        default=None,
        help="Focal Loss alpha: float(예: 0.75), 콤마구분 리스트, 또는 'auto'(Train 역빈도 가중치)",
    )

    # Augmentation & Few-shot subsampling
    aug_group = parser.add_mutually_exclusive_group()
    aug_group.add_argument("--use_aug", dest="use_aug", action="store_true", help="SMT 증강 활성화")
    aug_group.add_argument("--no_use_aug", dest="use_aug", action="store_false", help="SMT 증강 비활성화")
    parser.set_defaults(use_aug=None)

    parser.add_argument(
        "--train_ratio",
        type=float,
        default=None,
        help="Train 셋 층화 서브샘플링 비율 (기본: 1.0, 저자원 실험 예: 0.05, 0.10, 0.25)",
    )

    # Training Hyperparameters
    parser.add_argument("--epochs", type=int, default=None, help="학습 에폭 수")
    parser.add_argument("--batch_size", type=int, default=None, help="배치 크기")
    parser.add_argument("--lr", type=float, default=None, help="학습률 (기본: 3e-4)")
    parser.add_argument("--weight_decay", type=float, default=None, help="AdamW weight decay (기본: 1e-4)")
    parser.add_argument("--seed", type=int, default=None, help="난수 시드 (기본: 42)")
    parser.add_argument("--val_ratio", type=float, default=None, help="Validation 분할 비율 (기본: 0.2)")
    parser.add_argument("--image_size", type=int, default=None, help="입력 이미지 해상도 (기본: 224)")
    parser.add_argument("--sensor_seq_len", type=int, default=None, help="센서 시계열 길이 T (기본: 5)")
    parser.add_argument("--num_workers", type=int, default=None, help="DataLoader num_workers")
    parser.add_argument("--parse_workers", type=int, default=None, help="JSON 파싱 ThreadPoolExecutor 스레드 수")

    # Pretrained / timm / AMP / Dry-run
    pre_group = parser.add_mutually_exclusive_group()
    pre_group.add_argument("--pretrained", dest="pretrained", action="store_true", help="Pretrained 가중치 사용")
    pre_group.add_argument("--no_pretrained", dest="pretrained", action="store_false", help="랜덤 초기화 사용")
    parser.set_defaults(pretrained=None)

    timm_group = parser.add_mutually_exclusive_group()
    timm_group.add_argument("--use_timm", dest="use_timm", action="store_true", help="Vision 백본에 timm 사용")
    timm_group.add_argument("--no_use_timm", dest="use_timm", action="store_false", help="Vision 백본에 torchvision 사용")
    parser.set_defaults(use_timm=None)

    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="amp", action="store_true", help="CUDA AMP 활성화")
    amp_group.add_argument("--no_amp", dest="amp", action="store_false", help="AMP 비활성화")
    parser.set_defaults(amp=None)

    parser.add_argument(
        "--strict_full_counts",
        action="store_true",
        help="AI-Hub 전수 데이터 분할 건수(32,868 / 8,217 / 5,135) 엄격 검증 활성화",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="네트워크 다운로드 없이 소규모 합성/미니배치로 전체 학습·저장 파이프라인 빠른 검증",
    )
    return parser


def resolve_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Merge YAML default config with CLI argument overrides into a normalized config dict."""
    base_cfg = load_yaml_config(args.config) if (args.config and os.path.exists(args.config)) else {}

    paths_cfg = dict(base_cfg.get("paths", {}))
    data_cfg = dict(base_cfg.get("data", {}))
    model_cfg = dict(base_cfg.get("model", {}))
    loss_cfg = dict(base_cfg.get("loss", {}))
    train_cfg = dict(base_cfg.get("train", {}))
    aug_cfg = dict(base_cfg.get("augmentation", {}))

    task = args.task or data_cfg.get("task", "binary")
    vision_backbone = args.vision_backbone or model_cfg.get("vision_backbone", "resnet50")
    sensor_backbone = normalize_sensor_backbone_name(
        args.sensor_backbone or model_cfg.get("sensor_backbone", "1d_cnn")
    )
    fusion_mode = args.fusion_mode or model_cfg.get("fusion_mode", "gated")
    loss_name = args.loss or loss_cfg.get("name", "ce")

    use_aug = args.use_aug if args.use_aug is not None else bool(train_cfg.get("use_aug", False))
    train_ratio = (
        float(args.train_ratio)
        if args.train_ratio is not None
        else float(train_cfg.get("train_ratio", 1.0))
    )
    if not (0.0 < train_ratio <= 1.0):
        raise ValueError(f"--train_ratio는 (0.0, 1.0] 범위여야 합니다. 받은 값: {train_ratio}")

    pretrained = (
        args.pretrained
        if args.pretrained is not None
        else bool(model_cfg.get("pretrained", True))
    )
    if args.dry_run:
        # GEMINI.md & prompt requirement: never attempt network downloads during --dry_run
        pretrained = False

    use_timm = (
        args.use_timm
        if args.use_timm is not None
        else bool(model_cfg.get("use_timm", False))
    )
    amp_enabled = args.amp if args.amp is not None else bool(train_cfg.get("amp", True))

    default_exp_name = base_cfg.get("exp_name")
    if args.exp_name:
        exp_name = args.exp_name
    elif default_exp_name and not args.dry_run:
        exp_name = str(default_exp_name)
    else:
        aug_tag = "aug" if use_aug else "noaug"
        ratio_tag = f"r{int(round(train_ratio * 100))}"
        exp_name = f"{task}_{vision_backbone}_{sensor_backbone}_{fusion_mode}_{loss_name}_{aug_tag}_{ratio_tag}"
        if args.dry_run:
            exp_name = f"dryrun_{exp_name}"

    epochs_resolved = int(
        args.epochs
        if args.epochs is not None
        else (1 if args.dry_run else train_cfg.get("epochs", 10))
    )
    if epochs_resolved < 1:
        raise ValueError(f"--epochs는 1 이상이어야 합니다. 받은 값: {epochs_resolved}")

    resolved: Dict[str, Any] = {
        "exp_name": exp_name,
        "dry_run": bool(args.dry_run),
        "strict_full_counts": bool(args.strict_full_counts),
        "paths": {
            "data_dir": args.data_dir or paths_cfg.get("data_dir", "data/smt_data"),
            "output_dir": args.output_dir or paths_cfg.get("output_dir", "outputs"),
            "class_map_path": args.class_map_path
            or paths_cfg.get("class_map_path", "configs/class_map.json"),
        },
        "data": {
            "task": task,
            "val_ratio": float(
                args.val_ratio if args.val_ratio is not None else data_cfg.get("val_ratio", 0.2)
            ),
            "image_size": int(
                args.image_size if args.image_size is not None else data_cfg.get("image_size", 224)
            ),
            "sensor_seq_len": int(
                args.sensor_seq_len
                if args.sensor_seq_len is not None
                else data_cfg.get("sensor_seq_len", DEFAULT_SENSOR_SEQ_LEN)
            ),
            "sensor_features": list(data_cfg.get("sensor_features", SENSOR_FEATURES)),
            "imagenet_mean": list(data_cfg.get("imagenet_mean", [0.485, 0.456, 0.406])),
            "imagenet_std": list(data_cfg.get("imagenet_std", [0.229, 0.224, 0.225])),
            "num_workers": int(
                0
                if args.dry_run
                else (
                    args.num_workers
                    if args.num_workers is not None
                    else data_cfg.get("num_workers", 4)
                )
            ),
            "parse_workers": int(
                args.parse_workers
                if args.parse_workers is not None
                else data_cfg.get("parse_workers", 8)
            ),
        },
        "model": {
            "vision_backbone": vision_backbone,
            "sensor_backbone": sensor_backbone,
            "fusion_mode": fusion_mode,
            "vision_out_dim": int(model_cfg.get("vision_out_dim", 256)),
            "sensor_out_dim": int(model_cfg.get("sensor_out_dim", 128)),
            "dropout": float(model_cfg.get("dropout", 0.3)),
            "pretrained": pretrained,
            "use_timm": use_timm,
        },
        "loss": {
            "name": loss_name,
            "focal_gamma": float(
                args.focal_gamma
                if args.focal_gamma is not None
                else loss_cfg.get("focal_gamma", 2.0)
            ),
            "focal_alpha": _parse_focal_alpha(
                args.focal_alpha
                if args.focal_alpha is not None
                else loss_cfg.get("focal_alpha", None)
            ),
        },
        "train": {
            "seed": int(args.seed if args.seed is not None else train_cfg.get("seed", 42)),
            "batch_size": int(
                args.batch_size
                if args.batch_size is not None
                else (4 if args.dry_run else train_cfg.get("batch_size", 128))
            ),
            "epochs": epochs_resolved,
            "lr": float(args.lr if args.lr is not None else train_cfg.get("lr", 3.0e-4)),
            "weight_decay": float(
                args.weight_decay
                if args.weight_decay is not None
                else train_cfg.get("weight_decay", 1.0e-4)
            ),
            "train_ratio": train_ratio,
            "amp": amp_enabled,
            "use_aug": use_aug,
        },
        "augmentation": aug_cfg,
    }
    return resolved


# =====================================================================
# Main Training & Evaluation Orchestrator
# =====================================================================
def run_training(
    cfg: Dict[str, Any],
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Execute end-to-end training, validation selection, sealed test eval, and artifact saving."""
    seed = int(cfg["train"]["seed"])
    seed_everything(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["train"]["amp"] and device.type == "cuda")
    dry_run = bool(cfg.get("dry_run", False))

    exp_name = str(cfg["exp_name"])
    exp_dir = Path(cfg["paths"]["output_dir"]) / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    task = str(cfg["data"]["task"])
    train_ratio = float(cfg["train"]["train_ratio"])
    sensor_features = tuple(cfg["data"]["sensor_features"])
    sensor_seq_len = int(cfg["data"]["sensor_seq_len"])

    # Handle standalone --dry_run when real data_dir is not present on disk
    tmp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
    data_dir = Path(cfg["paths"]["data_dir"])
    class_map_path = Path(cfg["paths"]["class_map_path"])

    try:
        if dry_run and not data_dir.exists():
            tmp_ctx = tempfile.TemporaryDirectory(prefix="smt_dryrun_")
            tmp_root = Path(tmp_ctx.name)
            data_dir = _create_dry_run_synthetic_dataset(
                root=tmp_root / "smt_data",
                n_train_pool=40,
                n_test=10,
                seq_len=sensor_seq_len,
            )
            if task == "multiclass" and not class_map_path.exists():
                class_map_path = tmp_root / "class_map.json"
                inspect_class_distribution(
                    data_dir=data_dir,
                    output_csv=tmp_root / "class_distribution.csv",
                    class_map_path=class_map_path,
                    max_workers=2,
                    show_progress=False,
                )

        # Load class_map strictly from JSON for multiclass (GEMINI.md: never guess class mappings)
        class_map: Optional[Dict[str, Any]] = None
        if task == "multiclass":
            class_map = load_class_map(class_map_path)
            num_classes = int(class_map["num_classes"])
            idx_to_name = class_map.get("idx_to_name", {})
            class_names = [str(idx_to_name.get(str(i), f"class_{i}")) for i in range(num_classes)]
        else:
            num_classes = 2
            class_names = ["Normal (0)", "Defect (1)"]

        # 1. Zero-leakage data loading & splitting
        bundle: DataSplitBundle = load_and_split_metadata(
            data_dir=data_dir,
            seed=seed,
            val_ratio=float(cfg["data"]["val_ratio"]),
            sensor_features=sensor_features,
            sensor_seq_len=sensor_seq_len,
            max_workers=int(cfg["data"]["parse_workers"]),
            output_dir=None,  # Saved after optional --train_ratio subsampling
            strict_full_counts=bool(cfg.get("strict_full_counts", False)) and not dry_run,
            show_progress=show_progress,
        )

        # 2. Few-shot / low-resource stratified subsampling strictly on Train split
        train_records = stratified_subsample_records(
            train_records=bundle.train_records,
            train_ratio=train_ratio,
            task=task,
            class_map=class_map,
            seed=seed,
        )
        val_records = bundle.val_records
        test_records = bundle.test_records

        # Re-verify zero duplicates & zero overlap after subsampling
        verify_no_leakage(train_records, val_records, test_records)

        # Fit StandardScaler strictly on the final (possibly subsampled) Train split ONLY
        _, sensor_mean, sensor_std = fit_sensor_scaler(
            train_records=train_records,
            sensor_features=sensor_features,
        )
        scaler_stats_path = save_scaler_stats(
            save_path=exp_dir / "scaler_stats.json",
            sensor_mean=sensor_mean,
            sensor_std=sensor_std,
            sensor_features=sensor_features,
            num_train_samples=len(train_records),
        )

        # 3. Save resolved config.yaml into outputs/<exp_name>/config.yaml
        config_to_save = dict(cfg)
        config_to_save["resolved_runtime"] = {
            "device": str(device),
            "use_amp": use_amp,
            "num_classes": num_classes,
            "train_samples": len(train_records),
            "val_samples": len(val_records),
            "test_samples": len(test_records),
        }
        config_path = exp_dir / "config.yaml"
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(config_to_save, f, sort_keys=False, allow_unicode=True)

        # 4. DataLoaders (Val/Test ALWAYS deterministic with use_aug=False)
        train_loader, val_loader, test_loader = create_dataloaders(
            train_records=train_records,
            val_records=val_records,
            test_records=test_records,
            sensor_mean=sensor_mean,
            sensor_std=sensor_std,
            task=task,
            class_map=class_map,
            batch_size=int(cfg["train"]["batch_size"]),
            image_size=int(cfg["data"]["image_size"]),
            use_aug=bool(cfg["train"]["use_aug"]),
            aug_config=cfg.get("augmentation", {}),
            num_workers=int(cfg["data"]["num_workers"]),
            pin_memory=(device.type == "cuda"),
            drop_last_train=True,
        )

        # 5. Model & Loss
        model = build_multimodal_model(
            vision_backbone=cfg["model"]["vision_backbone"],
            sensor_backbone=cfg["model"]["sensor_backbone"],
            fusion_mode=cfg["model"]["fusion_mode"],
            num_classes=num_classes,
            vision_out_dim=int(cfg["model"]["vision_out_dim"]),
            sensor_out_dim=int(cfg["model"]["sensor_out_dim"]),
            dropout=float(cfg["model"]["dropout"]),
            pretrained=bool(cfg["model"]["pretrained"]),
            use_timm=bool(cfg["model"]["use_timm"]),
            allow_offline_fallback=True,
        ).to(device)

        total_params, trainable_params = count_parameters(model)

        focal_alpha = cfg["loss"]["focal_alpha"]
        if focal_alpha == "auto":
            train_labels_for_alpha = extract_record_labels(
                train_records, task=task, class_map=class_map
            )
            focal_alpha = compute_class_alpha(train_labels_for_alpha, num_classes=num_classes)

        criterion = build_loss(
            loss_name=cfg["loss"]["name"],
            num_classes=num_classes,
            gamma=float(cfg["loss"]["focal_gamma"]),
            alpha=focal_alpha,
        ).to(device)

        # 6. Optimizer, Scheduler, AMP GradScaler
        epochs = int(cfg["train"]["epochs"])
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg["train"]["lr"]),
            weight_decay=float(cfg["train"]["weight_decay"]),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(epochs, 1),
            eta_min=1e-6,
        )
        grad_scaler = _create_grad_scaler(device=device, enabled=use_amp)

        # 7. Training & Validation Selection Loop
        max_batches = 2 if dry_run else None
        best_val_f1 = -1.0
        best_val_loss = float("inf")
        best_epoch = 0
        history_rows: List[Dict[str, Any]] = []

        ckpt_path = exp_dir / "best_model.pt"
        history_path = exp_dir / "history.csv"

        start_time = time.perf_counter()
        for epoch in range(1, epochs + 1):
            lr_before = float(optimizer.param_groups[0]["lr"])
            tr = run_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                device=device,
                num_classes=num_classes,
                task=task,
                class_names=class_names,
                optimizer=optimizer,
                grad_scaler=grad_scaler,
                use_amp=use_amp,
                desc=f"Epoch {epoch}/{epochs} [Train]",
                max_batches=max_batches,
                show_progress=show_progress,
            )
            va = run_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                num_classes=num_classes,
                task=task,
                class_names=class_names,
                optimizer=None,
                grad_scaler=None,
                use_amp=use_amp,
                desc=f"Epoch {epoch}/{epochs} [Val]",
                max_batches=max_batches,
                show_progress=show_progress,
            )
            scheduler.step()

            row: Dict[str, Any] = {
                "epoch": epoch,
                "lr": lr_before,
                "train_loss": tr["loss"],
                "train_acc": tr["accuracy"],
                "train_f1": tr["f1"],
                "val_loss": va["loss"],
                "val_acc": va["accuracy"],
                "val_precision": va["precision"],
                "val_recall": va["recall"],
                "val_f1": va["f1"],
                "val_macro_f1": va["macro_f1"],
                "val_auc": va["roc_auc"],
            }
            if va["gate_stats"] is not None:
                row["val_g_v_mean"] = va["gate_stats"]["g_v_mean"]
                row["val_g_s_mean"] = va["gate_stats"]["g_s_mean"]
            history_rows.append(row)
            pd.DataFrame(history_rows).to_csv(history_path, index=False)

            is_best = (va["f1"] > best_val_f1) or (
                va["f1"] == best_val_f1 and va["loss"] < best_val_loss
            )
            if is_best:
                best_val_f1 = float(va["f1"])
                best_val_loss = float(va["loss"])
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": best_epoch,
                        "best_val_f1": best_val_f1,
                        "best_val_loss": best_val_loss,
                        "config": cfg,
                        "task": task,
                        "num_classes": num_classes,
                        "class_names": class_names,
                        "vision_backbone": cfg["model"]["vision_backbone"],
                        "sensor_backbone": cfg["model"]["sensor_backbone"],
                        "fusion_mode": cfg["model"]["fusion_mode"],
                        "loss": cfg["loss"]["name"],
                        "sensor_mean": sensor_mean.tolist(),
                        "sensor_std": sensor_std.tolist(),
                        "model_state_dict": model.state_dict(),
                    },
                    ckpt_path,
                )

            if show_progress:
                print(
                    f"Epoch [{epoch:02d}/{epochs}] (lr={lr_before:.6f}) | "
                    f"Train Loss: {tr['loss']:.4f}, F1: {tr['f1']:.4f} || "
                    f"Val Loss: {va['loss']:.4f}, Acc: {va['accuracy']:.4f}, "
                    f"Rec: {va['recall']:.4f}, F1: {va['f1']:.4f}, AUC: {va['roc_auc']:.4f}"
                )

        elapsed_sec = time.perf_counter() - start_time

        # 8. Reload Best Checkpoint & Evaluate ONCE on Sealed Independent Test Set
        best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])

        val_final = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            task=task,
            class_names=class_names,
            use_amp=use_amp,
            desc="[Best Val Eval]",
            max_batches=max_batches,
            show_progress=show_progress,
        )
        test_final = run_epoch(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            task=task,
            class_names=class_names,
            use_amp=use_amp,
            desc="[Sealed Test Eval]",
            max_batches=max_batches,
            show_progress=show_progress,
        )

        cm_path = save_confusion_matrix_plot(
            cm=test_final["confusion_matrix"],
            class_names=class_names,
            save_path=exp_dir / "confusion_matrix.png",
            title=f"{exp_name} - Sealed Test Confusion Matrix",
            class_map=class_map,
        )

        eval_report: Dict[str, Any] = {
            "exp_name": exp_name,
            "task": task,
            "num_classes": num_classes,
            "class_names": class_names,
            "vision_backbone": cfg["model"]["vision_backbone"],
            "sensor_backbone": cfg["model"]["sensor_backbone"],
            "fusion_mode": cfg["model"]["fusion_mode"],
            "loss": cfg["loss"]["name"],
            "focal_gamma": float(cfg["loss"]["focal_gamma"]),
            "focal_alpha": focal_alpha,
            "use_aug": bool(cfg["train"]["use_aug"]),
            "train_ratio": train_ratio,
            "seed": seed,
            "dry_run": dry_run,
            "device": str(device),
            "use_amp": use_amp,
            "params_total": total_params,
            "params_M": round(total_params / 1e6, 4),
            "trainable_params_M": round(trainable_params / 1e6, 4),
            "best_epoch": best_epoch,
            "best_val_f1": round(best_val_f1, 6),
            "elapsed_sec": round(elapsed_sec, 3),
            "split_counts": {
                "train_full": len(bundle.train_records),
                "train_used": len(train_records),
                "val": len(val_records),
                "test_sealed": len(test_records),
                "train_ratio": train_ratio,
            },
            "val_metrics": {
                k: v for k, v in val_final.items() if k not in ("y_true", "y_pred")
            },
            "test_metrics": {
                k: v for k, v in test_final.items() if k not in ("y_true", "y_pred")
            },
            "artifacts": {
                "config_yaml": str(config_path),
                "scaler_stats_json": str(scaler_stats_path),
                "history_csv": str(history_path),
                "best_model_pt": str(ckpt_path),
                "confusion_matrix_png": str(cm_path),
                "eval_report_json": str(exp_dir / "eval_report.json"),
            },
        }
        report_path = exp_dir / "eval_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(eval_report, f, indent=2, ensure_ascii=False)

        return eval_report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = resolve_config(args)
    report = run_training(cfg, show_progress=True)
    print(
        f"\n[DONE] exp_name={report['exp_name']} | "
        f"Params={report['params_M']:.2f}M | "
        f"Best Val F1={report['best_val_f1']:.4f} | "
        f"Test Acc={report['test_metrics']['accuracy']:.4f}, "
        f"Test F1={report['test_metrics']['f1']:.4f}"
    )
    print(f"[ARTIFACTS] Saved under: {Path(cfg['paths']['output_dir']) / cfg['exp_name']}")
    return report


if __name__ == "__main__":
    main()
