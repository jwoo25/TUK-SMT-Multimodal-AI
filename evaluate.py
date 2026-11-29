"""Comprehensive Robustness Evaluation & False-Negative (FN) Anatomy Pipeline.

Evaluates a trained SMT multimodal checkpoint (``best_model.pt``) strictly on the
**sealed independent Test set** (5,135 AI-Hub Validation pairs) across:

1. **Clean Test** (baseline, no degradation)
2. **Reproducible Harsh-Environment Benchmark** (via ``src.benchmark.degradation``):
   - Vision: ``gaussian_blur`` (s=1,2,3), ``illumination_shift`` (s=1,2,3)
   - Sensor: ``sensor_noise`` (s=1,2,3), ``channel_dropout`` (s=1,2,3),
     ``sensor_full_dropout`` (100% 0-Masking)

Exported Paper Artifacts (under ``--output_dir``)
-------------------------------------------------
- ``robustness_summary.csv`` & ``robustness_summary.json``:
  Accuracy, Precision, Recall, Binary F1, Macro F1, Primary F1, ROC-AUC,
  performance drop vs Clean (``delta_f1``, ``delta_binary_f1``, ``delta_macro_f1``),
  and modality gate shifts (``g_v_mean``, ``g_s_mean``, ``delta_g_v``, ``delta_g_s``).
- ``fn_analysis.csv``:
  Exhaustive extraction of all False Negative (missed defect) samples with
  canonical unique ID, actual fine-grained defect label, predicted probabilities,
  and per-sample modality gate weights (``g_v``, ``g_s``).

CLI Usage
---------
Evaluate a trained checkpoint on the sealed Test set::

    python evaluate.py \\
        --checkpoint outputs/exp_gated/best_model.pt \\
        --data_dir data/smt_data \\
        --output_dir outputs/exp_gated/eval_benchmark \\
        --severities 1 2 3 --seed 42

Offline dry-run verification (synthetic Test set & dummy checkpoint)::

    python evaluate.py --dry_run --output_dir outputs/eval_dryrun
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.benchmark.degradation import (
    ALL_DEGRADATIONS,
    VALID_ILLUMINATION_MODES,
    VALID_SEVERITIES,
    DegradationSpec,
    DegradedSMTTestDataset,
    _create_synthetic_validation_dir,
    build_benchmark_suite,
    load_sealed_test_records,
)
from src.data.dataset import load_class_map, resolve_representative_category_id
from src.data.indexing import (
    DEFAULT_SENSOR_SEQ_LEN,
    SENSOR_FEATURES,
    is_defect_category,
    is_defect_category_name,
    load_scaler_stats,
    seed_everything,
)
from src.models.fusion import (
    SMTMultimodalClassifier,
    build_multimodal_model,
    count_parameters,
    unpack_model_output,
)

FN_ANALYSIS_COLUMNS: List[str] = [
    "sample_id",
    "raw_id",
    "condition",
    "image_path",
    "true_binary_label",
    "true_label",
    "pred_label",
    "true_defect_category_id",
    "true_defect_label",
    "all_defect_labels",
    "pred_prob_defect",
    "pred_prob_normal",
    "pred_prob_true_class",
    "pred_prob_pred_class",
    "g_v",
    "g_s",
]


# =====================================================================
# Checkpoint & Train-Only Scaler Loading (Zero Test Leakage)
# =====================================================================
def load_checkpoint_bundle(
    checkpoint_path: Union[str, Path],
    device: torch.device,
    scaler_stats_path: Optional[Union[str, Path]] = None,
    class_map_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load model, metadata, and Train-only scaler statistics from a trained checkpoint."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"체크포인트 파일을 찾을 수 없습니다: {ckpt_file}")

    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})

    task = str(ckpt.get("task", data_cfg.get("task", "binary")))
    num_classes = int(ckpt.get("num_classes", 2))
    vision_backbone = str(ckpt.get("vision_backbone", model_cfg.get("vision_backbone", "resnet50")))
    sensor_backbone = str(ckpt.get("sensor_backbone", model_cfg.get("sensor_backbone", "1d_cnn")))
    fusion_mode = str(ckpt.get("fusion_mode", model_cfg.get("fusion_mode", "gated")))
    class_names = list(
        ckpt.get(
            "class_names",
            ["Normal (0)", "Defect (1)"] if num_classes == 2 else [f"class_{i}" for i in range(num_classes)],
        )
    )

    model = build_multimodal_model(
        vision_backbone=vision_backbone,
        sensor_backbone=sensor_backbone,
        fusion_mode=fusion_mode,
        num_classes=num_classes,
        vision_out_dim=int(model_cfg.get("vision_out_dim", 256)),
        sensor_out_dim=int(model_cfg.get("sensor_out_dim", 128)),
        dropout=float(model_cfg.get("dropout", 0.3)),
        pretrained=False,
        use_timm=bool(model_cfg.get("use_timm", False)),
        allow_offline_fallback=True,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Load Train-only StandardScaler statistics (NEVER fit on Test)
    sensor_features = tuple(data_cfg.get("sensor_features", SENSOR_FEATURES))
    if scaler_stats_path is not None and os.path.exists(scaler_stats_path):
        sensor_mean, sensor_std, scaler_payload = load_scaler_stats(scaler_stats_path)
        sensor_features = tuple(scaler_payload.get("features", sensor_features))
        scaler_source = str(scaler_stats_path)
    elif (ckpt_file.parent / "scaler_stats.json").exists():
        sibling = ckpt_file.parent / "scaler_stats.json"
        sensor_mean, sensor_std, scaler_payload = load_scaler_stats(sibling)
        sensor_features = tuple(scaler_payload.get("features", sensor_features))
        scaler_source = str(sibling)
    elif "sensor_mean" in ckpt and "sensor_std" in ckpt:
        sensor_mean = np.asarray(ckpt["sensor_mean"], dtype=np.float32)
        sensor_std = np.asarray(ckpt["sensor_std"], dtype=np.float32)
        scaler_source = f"checkpoint:{ckpt_file.name}"
    else:
        raise FileNotFoundError(
            "Train 전용 scaler_stats.json 또는 체크포인트 내 sensor_mean/sensor_std를 찾을 수 없습니다. "
            "(GEMINI.md 규칙상 Test 셋으로 스케일러를 적합할 수 없습니다.)"
        )

    class_map: Optional[Dict[str, Any]] = None
    resolved_cmap_path = class_map_path or cfg.get("paths", {}).get("class_map_path")
    if task == "multiclass":
        if resolved_cmap_path is None:
            raise ValueError("multiclass 체크포인트 평가에는 --class_map_path가 필요합니다.")
        class_map = load_class_map(resolved_cmap_path)
    elif resolved_cmap_path and os.path.exists(resolved_cmap_path):
        try:
            class_map = load_class_map(resolved_cmap_path)
        except Exception:
            class_map = None

    total_params, _ = count_parameters(model)
    return {
        "model": model,
        "checkpoint_path": str(ckpt_file),
        "task": task,
        "num_classes": num_classes,
        "class_names": class_names,
        "class_map": class_map,
        "vision_backbone": vision_backbone,
        "sensor_backbone": sensor_backbone,
        "fusion_mode": fusion_mode,
        "image_size": int(data_cfg.get("image_size", 224)),
        "sensor_seq_len": int(data_cfg.get("sensor_seq_len", DEFAULT_SENSOR_SEQ_LEN)),
        "sensor_features": sensor_features,
        "sensor_mean": sensor_mean,
        "sensor_std": sensor_std,
        "scaler_source": scaler_source,
        "params_total": total_params,
        "params_m": round(total_params / 1e6, 4),
    }


def _resolve_defect_class_indices(
    task: str,
    num_classes: int,
    class_names: Sequence[str],
    class_map: Optional[Dict[str, Any]] = None,
) -> Set[int]:
    """Identify which model class indices correspond to Defect (불량) classes."""
    if task == "binary" or num_classes == 2:
        return {1}

    defect_indices: Set[int] = set()
    if class_map is not None:
        defect_cids = {int(c) for c in class_map.get("defect_category_ids", [])}
        normal_cids = {int(c) for c in class_map.get("normal_category_ids", [])}
        idx_to_cid = class_map.get("idx_to_category_id", {})
        idx_to_name = class_map.get("idx_to_name", {})
        for idx in range(num_classes):
            raw_cid = idx_to_cid.get(str(idx))
            cname = str(idx_to_name.get(str(idx), class_names[idx] if idx < len(class_names) else ""))
            if raw_cid is not None:
                cid_int = int(raw_cid)
                if cid_int in normal_cids and cid_int not in defect_cids:
                    continue
                if cid_int in defect_cids or is_defect_category(cid_int, cname):
                    defect_indices.add(idx)
            elif is_defect_category_name(cname) is True:
                defect_indices.add(idx)
    else:
        for idx, cname in enumerate(class_names):
            if is_defect_category_name(str(cname)) is True:
                defect_indices.add(idx)
    return defect_indices


def _resolve_detailed_defect_info(
    rec: Dict[str, Any],
    class_map: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[int], str, str]:
    """Extract representative fine-grained defect category_id, label name, and all defect labels."""
    anns = rec.get("annotations", [])
    rep_cid = resolve_representative_category_id(anns)

    cid_to_name: Dict[int, str] = {}
    if class_map and "category_id_to_name" in class_map:
        cid_to_name.update({int(k): str(v) for k, v in class_map["category_id_to_name"].items()})

    defect_labels_ordered: List[str] = []
    for ann in anns:
        if not isinstance(ann, dict) or ann.get("category_id") is None:
            continue
        cid = int(ann["category_id"])
        cname = str(ann.get("category_name", "")).strip() or cid_to_name.get(cid, f"category_{cid}")
        cid_to_name.setdefault(cid, cname)
        ann_is_def = bool(ann.get("is_defect", is_defect_category(cid, cname)))
        if ann_is_def and cname not in defect_labels_ordered:
            defect_labels_ordered.append(cname)

    if rep_cid is not None:
        rep_label = cid_to_name.get(rep_cid, f"category_{rep_cid}")
    elif defect_labels_ordered:
        rep_label = defect_labels_ordered[0]
    else:
        rep_label = "unknown_defect" if int(rec.get("binary_label", 0)) == 1 else "normal"

    all_labels_str = ";".join(defect_labels_ordered) if defect_labels_ordered else rep_label
    return rep_cid, rep_label, all_labels_str


# =====================================================================
# Condition-Level Inference, Metrics, and FN Dissection
# =====================================================================
def evaluate_single_condition(
    model: nn.Module,
    test_records: Sequence[Dict[str, Any]],
    sensor_mean: np.ndarray,
    sensor_std: np.ndarray,
    spec: DegradationSpec,
    device: torch.device,
    task: str = "binary",
    num_classes: int = 2,
    class_names: Sequence[str] = ("Normal (0)", "Defect (1)"),
    class_map: Optional[Dict[str, Any]] = None,
    image_size: int = 224,
    sensor_features: Sequence[str] = SENSOR_FEATURES,
    batch_size: int = 64,
    num_workers: int = 0,
    max_batches: Optional[int] = None,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Run deterministic evaluation for one ``DegradationSpec`` condition on sealed Test records."""
    dataset = DegradedSMTTestDataset(
        records=test_records,
        sensor_mean=sensor_mean,
        sensor_std=sensor_std,
        degradation=spec.name,
        severity=spec.severity,
        seed=spec.seed,
        task=task,
        class_map=class_map,
        image_size=image_size,
        illumination_mode=spec.illumination_mode,
        dropout_channels=spec.dropout_channels,
        sensor_features=sensor_features,
        return_index=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model.eval()
    all_indices: List[int] = []
    all_true: List[int] = []
    all_pred: List[int] = []
    all_probs: List[np.ndarray] = []
    all_g_v: List[np.ndarray] = []
    all_g_s: List[np.ndarray] = []

    iterator: Any = loader
    if show_progress:
        iterator = tqdm(loader, desc=f"[Eval {spec.condition_id}]", leave=False)

    with torch.no_grad():
        for batch_idx, (imgs, sensors, labels, indices) in enumerate(iterator):
            if max_batches is not None and batch_idx >= max_batches:
                break

            imgs = imgs.to(device, non_blocking=True)
            sensors = sensors.to(device, non_blocking=True)

            raw_out = model(imgs, sensors)
            logits, gates = unpack_model_output(raw_out)
            probs = torch.softmax(logits.float(), dim=-1)
            preds = torch.argmax(probs, dim=-1)

            all_indices.extend([int(i) for i in indices.tolist()])
            all_true.extend([int(y) for y in labels.tolist()])
            all_pred.extend([int(p) for p in preds.cpu().tolist()])
            all_probs.append(probs.cpu().numpy())

            if gates is not None and "g_v" in gates and "g_s" in gates:
                all_g_v.append(gates["g_v"].detach().float().cpu().numpy().reshape(-1))
                all_g_s.append(gates["g_s"].detach().float().cpu().numpy().reshape(-1))

    n_samples = len(all_true)
    probs_arr = (
        np.concatenate(all_probs, axis=0)
        if all_probs
        else np.zeros((0, num_classes), dtype=np.float32)
    )
    y_true_arr = np.asarray(all_true, dtype=np.int64)
    y_pred_arr = np.asarray(all_pred, dtype=np.int64)

    defect_indices = _resolve_defect_class_indices(
        task=task,
        num_classes=num_classes,
        class_names=class_names,
        class_map=class_map,
    )
    normal_indices = sorted(set(range(num_classes)) - defect_indices)
    defect_indices_sorted = sorted(defect_indices)

    acc = float(accuracy_score(y_true_arr, y_pred_arr)) if n_samples > 0 else 0.0
    macro_f1 = (
        float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
        if n_samples > 0
        else 0.0
    )

    if task == "binary" and num_classes == 2:
        precision = float(precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
        recall = float(recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
        binary_f1 = float(f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
        primary_f1 = binary_f1
        try:
            roc_auc = float(roc_auc_score(y_true_arr, probs_arr[:, 1]))
        except ValueError:
            roc_auc = 0.0
    else:
        precision = float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
        recall = float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
        primary_f1 = macro_f1
        # Also compute derived Defect-vs-Normal Binary F1 for unified cross-task reporting
        y_true_bin = np.array(
            [
                int(test_records[i].get("binary_label", 1 if y in defect_indices else 0))
                for i, y in zip(all_indices, all_true, strict=True)
            ],
            dtype=np.int64,
        )
        y_pred_bin = np.array(
            [1 if p in defect_indices else 0 for p in all_pred],
            dtype=np.int64,
        )
        binary_f1 = float(f1_score(y_true_bin, y_pred_bin, pos_label=1, zero_division=0))
        try:
            roc_auc = float(
                roc_auc_score(
                    y_true_arr,
                    probs_arr,
                    multi_class="ovr",
                    average="macro",
                    labels=list(range(num_classes)),
                )
            )
        except ValueError:
            roc_auc = 0.0

    gv_arr = np.concatenate(all_g_v, axis=0) if all_g_v else None
    gs_arr = np.concatenate(all_g_s, axis=0) if all_g_s else None

    # Exhaustive False Negative (FN) extraction
    fn_rows: List[Dict[str, Any]] = []
    for pos, (rec_idx, yt, yp) in enumerate(zip(all_indices, all_true, all_pred, strict=True)):
        rec = test_records[rec_idx]
        true_is_defect = (
            (yt == 1)
            if (task == "binary" and num_classes == 2)
            else (int(rec.get("binary_label", 1 if yt in defect_indices else 0)) == 1)
        )
        pred_is_defect = (
            (yp == 1)
            if (task == "binary" and num_classes == 2)
            else (yp in defect_indices)
        )
        if true_is_defect and not pred_is_defect:
            rep_cid, rep_label, all_def_labels = _resolve_detailed_defect_info(rec, class_map=class_map)
            p_vec = probs_arr[pos]
            prob_defect = (
                float(p_vec[1])
                if (task == "binary" and num_classes == 2)
                else float(p_vec[defect_indices_sorted].sum()) if defect_indices_sorted else 0.0
            )
            prob_normal = (
                float(p_vec[0])
                if (task == "binary" and num_classes == 2)
                else float(p_vec[normal_indices].sum()) if normal_indices else 0.0
            )
            fn_rows.append(
                {
                    "sample_id": str(rec["id"]),
                    "raw_id": str(rec.get("raw_id", rec["id"])),
                    "condition": spec.condition_id,
                    "image_path": str(rec["image"]),
                    "true_binary_label": 1,
                    "true_label": int(yt),
                    "pred_label": int(yp),
                    "true_defect_category_id": int(rep_cid) if rep_cid is not None else -1,
                    "true_defect_label": rep_label,
                    "all_defect_labels": all_def_labels,
                    "pred_prob_defect": round(prob_defect, 6),
                    "pred_prob_normal": round(prob_normal, 6),
                    "pred_prob_true_class": round(float(p_vec[yt]), 6),
                    "pred_prob_pred_class": round(float(p_vec[yp]), 6),
                    "g_v": round(float(gv_arr[pos]), 6) if gv_arr is not None else np.nan,
                    "g_s": round(float(gs_arr[pos]), 6) if gs_arr is not None else np.nan,
                }
            )

    fn_rows.sort(key=lambda r: (r["condition"], r["pred_prob_defect"], r["sample_id"]))

    metrics_row: Dict[str, Any] = {
        "condition": spec.condition_id,
        "degradation": spec.name,
        "severity": int(spec.severity),
        "num_samples": n_samples,
        "accuracy": round(acc, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "binary_f1": round(binary_f1, 6),
        "macro_f1": round(macro_f1, 6),
        "f1": round(primary_f1, 6),
        "roc_auc": round(roc_auc, 6),
        "delta_f1": 0.0,
        "delta_binary_f1": 0.0,
        "delta_macro_f1": 0.0,
        "g_v_mean": round(float(gv_arr.mean()), 6) if gv_arr is not None else None,
        "g_v_std": round(float(gv_arr.std()), 6) if gv_arr is not None else None,
        "delta_g_v": 0.0 if gv_arr is not None else None,
        "g_s_mean": round(float(gs_arr.mean()), 6) if gs_arr is not None else None,
        "g_s_std": round(float(gs_arr.std()), 6) if gs_arr is not None else None,
        "delta_g_s": 0.0 if gs_arr is not None else None,
        "fn_count": len(fn_rows),
    }

    return {
        "metrics": metrics_row,
        "fn_rows": fn_rows,
    }


def run_comprehensive_evaluation(
    checkpoint_path: Union[str, Path],
    data_dir: Union[str, Path],
    output_dir: Union[str, Path],
    scaler_stats_path: Optional[Union[str, Path]] = None,
    class_map_path: Optional[Union[str, Path]] = None,
    degradations: Sequence[str] = ALL_DEGRADATIONS,
    severities: Sequence[int] = VALID_SEVERITIES,
    seed: int = 42,
    illumination_mode: str = "mixed",
    dropout_channels: Optional[Sequence[Union[int, str]]] = None,
    batch_size: int = 64,
    num_workers: int = 0,
    parse_workers: int = 8,
    device_str: Optional[str] = None,
    fn_all_conditions: bool = False,
    strict_full_counts: bool = False,
    max_batches: Optional[int] = None,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Run Clean + Harsh-Environment benchmark evaluation and export CSV/JSON reports."""
    seed_everything(int(seed))
    if device_str:
        device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_checkpoint_bundle(
        checkpoint_path=checkpoint_path,
        device=device,
        scaler_stats_path=scaler_stats_path,
        class_map_path=class_map_path,
    )

    test_records = load_sealed_test_records(
        data_dir=data_dir,
        sensor_features=bundle["sensor_features"],
        sensor_seq_len=bundle["sensor_seq_len"],
        max_workers=int(parse_workers),
        strict_full_counts=bool(strict_full_counts),
        show_progress=show_progress,
    )

    specs = build_benchmark_suite(
        degradations=degradations,
        severities=severities,
        seed=int(seed),
        include_clean=True,
        illumination_mode=illumination_mode,
        dropout_channels=dropout_channels,
    )

    summary_rows: List[Dict[str, Any]] = []
    all_fn_rows: List[Dict[str, Any]] = []
    clean_baseline: Optional[Dict[str, Any]] = None

    for spec in specs:
        res = evaluate_single_condition(
            model=bundle["model"],
            test_records=test_records,
            sensor_mean=bundle["sensor_mean"],
            sensor_std=bundle["sensor_std"],
            spec=spec,
            device=device,
            task=bundle["task"],
            num_classes=bundle["num_classes"],
            class_names=bundle["class_names"],
            class_map=bundle["class_map"],
            image_size=bundle["image_size"],
            sensor_features=bundle["sensor_features"],
            batch_size=int(batch_size),
            num_workers=int(num_workers),
            max_batches=max_batches,
            show_progress=show_progress,
        )
        row = res["metrics"]

        if spec.name == "clean":
            clean_baseline = dict(row)
            all_fn_rows.extend(res["fn_rows"])
        else:
            assert clean_baseline is not None
            row["delta_f1"] = round(float(row["f1"]) - float(clean_baseline["f1"]), 6)
            row["delta_binary_f1"] = round(
                float(row["binary_f1"]) - float(clean_baseline["binary_f1"]), 6
            )
            row["delta_macro_f1"] = round(
                float(row["macro_f1"]) - float(clean_baseline["macro_f1"]), 6
            )
            if row["g_v_mean"] is not None and clean_baseline["g_v_mean"] is not None:
                row["delta_g_v"] = round(
                    float(row["g_v_mean"]) - float(clean_baseline["g_v_mean"]), 6
                )
            if row["g_s_mean"] is not None and clean_baseline["g_s_mean"] is not None:
                row["delta_g_s"] = round(
                    float(row["g_s_mean"]) - float(clean_baseline["g_s_mean"]), 6
                )
            if fn_all_conditions:
                all_fn_rows.extend(res["fn_rows"])

        summary_rows.append(row)

    # 1. Save robustness_summary.csv
    summary_df = pd.DataFrame(summary_rows)
    summary_csv_path = out_dir / "robustness_summary.csv"
    summary_df.to_csv(summary_csv_path, index=False)

    # 2. Save fn_analysis.csv (always preserve full header schema even when 0 FN)
    fn_df = pd.DataFrame(all_fn_rows, columns=FN_ANALYSIS_COLUMNS)
    fn_csv_path = out_dir / "fn_analysis.csv"
    fn_df.to_csv(fn_csv_path, index=False)

    # Aggregate FN counts by fine-grained defect label for JSON summary
    fn_by_defect: Dict[str, int] = {}
    if len(fn_df) > 0:
        counts = fn_df["true_defect_label"].value_counts()
        fn_by_defect = {str(k): int(v) for k, v in counts.items()}

    # 3. Save robustness_summary.json
    summary_payload: Dict[str, Any] = {
        "checkpoint": bundle["checkpoint_path"],
        "scaler_source": bundle["scaler_source"],
        "device": str(device),
        "seed": int(seed),
        "task": bundle["task"],
        "num_classes": bundle["num_classes"],
        "class_names": bundle["class_names"],
        "vision_backbone": bundle["vision_backbone"],
        "sensor_backbone": bundle["sensor_backbone"],
        "fusion_mode": bundle["fusion_mode"],
        "params_total": bundle["params_total"],
        "params_m": bundle["params_m"],
        "num_sealed_test_samples": len(test_records),
        "clean_baseline": clean_baseline,
        "conditions": summary_rows,
        "fn_summary": {
            "scope": "all_conditions" if fn_all_conditions else "clean_only",
            "total_fn": len(all_fn_rows),
            "by_defect_label": fn_by_defect,
        },
        "artifacts": {
            "robustness_summary_csv": str(summary_csv_path),
            "robustness_summary_json": str(out_dir / "robustness_summary.json"),
            "fn_analysis_csv": str(fn_csv_path),
        },
    }
    summary_json_path = out_dir / "robustness_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    return summary_payload


# =====================================================================
# CLI Parser & Standalone Dry-Run Entry Point
# =====================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SMT Multimodal Comprehensive Robustness Benchmark & FN Error Anatomy"
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="학습된 best_model.pt 경로")
    parser.add_argument("--data_dir", type=str, default="data/smt_data", help="데이터셋 루트 경로")
    parser.add_argument("--output_dir", type=str, default=None, help="평가 결과 저장 디렉토리")
    parser.add_argument("--scaler_stats", type=str, default=None, help="Train 전용 scaler_stats.json 경로")
    parser.add_argument("--class_map_path", type=str, default=None, help="multiclass class_map.json 경로")
    parser.add_argument(
        "--degradations",
        type=str,
        nargs="+",
        choices=list(ALL_DEGRADATIONS),
        default=list(ALL_DEGRADATIONS),
        help="평가할 악조건 열화 시나리오 목록",
    )
    parser.add_argument(
        "--severities",
        type=int,
        nargs="+",
        choices=[1, 2, 3],
        default=[1, 2, 3],
        help="평가할 열화 강도 목록 (기본: 1 2 3)",
    )
    parser.add_argument(
        "--illumination_mode",
        type=str,
        choices=list(VALID_ILLUMINATION_MODES),
        default="mixed",
        help="illumination_shift 모드 (기본: mixed)",
    )
    parser.add_argument(
        "--dropout_channels",
        type=str,
        nargs="+",
        default=None,
        help="channel_dropout 시 고정 결측시킬 채널명/인덱스",
    )
    parser.add_argument("--seed", type=int, default=42, help="결정론적 평가 시드 (기본: 42)")
    parser.add_argument("--batch_size", type=int, default=64, help="추론 배치 크기 (기본: 64)")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader num_workers")
    parser.add_argument("--parse_workers", type=int, default=8, help="JSON 파싱 스레드 수")
    parser.add_argument("--device", type=str, default=None, help="실행 디바이스 (예: cuda, cpu)")
    parser.add_argument(
        "--fn_all_conditions",
        action="store_true",
        help="Clean Test 외 모든 악조건에서의 FN 샘플도 fn_analysis.csv에 함께 추출",
    )
    parser.add_argument(
        "--strict_full_counts",
        action="store_true",
        help="봉인 Test 5,135건 엄격 검증 활성화",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="합성 Test 셋과 더미 체크포인트로 전체 평가·FN 해부 파이프라인 빠른 검증",
    )
    return parser


def _create_dummy_checkpoint(
    ckpt_path: Path,
    sensor_mean: np.ndarray,
    sensor_std: np.ndarray,
    fusion_mode: str = "gated",
    seed: int = 42,
) -> Path:
    """Create a tiny offline dummy checkpoint for standalone ``--dry_run`` execution."""
    seed_everything(seed)
    model = SMTMultimodalClassifier(
        vision_backbone="mobilenet_v3_small",
        sensor_backbone="1d_cnn",
        fusion_mode=fusion_mode,
        num_classes=2,
        pretrained=False,
    )
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": 1,
            "best_val_f1": 0.5,
            "task": "binary",
            "num_classes": 2,
            "class_names": ["Normal (0)", "Defect (1)"],
            "vision_backbone": "mobilenet_v3_small",
            "sensor_backbone": "1d_cnn",
            "fusion_mode": fusion_mode,
            "sensor_mean": sensor_mean.tolist(),
            "sensor_std": sensor_std.tolist(),
            "config": {
                "data": {"task": "binary", "image_size": 224, "sensor_seq_len": DEFAULT_SENSOR_SEQ_LEN},
                "model": {
                    "vision_backbone": "mobilenet_v3_small",
                    "sensor_backbone": "1d_cnn",
                    "fusion_mode": fusion_mode,
                    "vision_out_dim": 256,
                    "sensor_out_dim": 128,
                    "dropout": 0.3,
                    "pretrained": False,
                    "use_timm": False,
                },
            },
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    return ckpt_path


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    tmp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None

    try:
        ckpt_path = args.checkpoint
        data_dir = Path(args.data_dir)
        out_dir = Path(args.output_dir) if args.output_dir else (
            Path(ckpt_path).parent / "eval_benchmark" if ckpt_path else Path("outputs/eval_benchmark")
        )

        if args.dry_run and (ckpt_path is None or not data_dir.exists()):
            tmp_ctx = tempfile.TemporaryDirectory(prefix="smt_eval_dryrun_")
            tmp_root = Path(tmp_ctx.name)
            if not data_dir.exists():
                data_dir, s_mean, s_std = _create_synthetic_validation_dir(
                    tmp_root / "smt_data", n_samples=12
                )
            else:
                s_mean = np.zeros(5, dtype=np.float32)
                s_std = np.ones(5, dtype=np.float32)
            if ckpt_path is None:
                ckpt_path = str(
                    _create_dummy_checkpoint(
                        tmp_root / "dummy_best_model.pt",
                        sensor_mean=s_mean,
                        sensor_std=s_std,
                        seed=int(args.seed),
                    )
                )

        if ckpt_path is None:
            raise ValueError("--checkpoint 경로를 지정하거나 --dry_run 모드를 사용하세요.")

        report = run_comprehensive_evaluation(
            checkpoint_path=ckpt_path,
            data_dir=data_dir,
            output_dir=out_dir,
            scaler_stats_path=args.scaler_stats,
            class_map_path=args.class_map_path,
            degradations=args.degradations,
            severities=[1, 2] if (args.dry_run and args.severities == [1, 2, 3]) else args.severities,
            seed=int(args.seed),
            illumination_mode=args.illumination_mode,
            dropout_channels=args.dropout_channels,
            batch_size=4 if args.dry_run else int(args.batch_size),
            num_workers=0 if args.dry_run else int(args.num_workers),
            parse_workers=2 if args.dry_run else int(args.parse_workers),
            device_str=args.device,
            fn_all_conditions=bool(args.fn_all_conditions),
            strict_full_counts=bool(args.strict_full_counts) and not args.dry_run,
            max_batches=2 if args.dry_run else None,
            show_progress=not args.dry_run,
        )

        clean = report["clean_baseline"]
        print(
            f"\n[EVAL DONE] conditions={len(report['conditions'])} | "
            f"Clean Acc={clean['accuracy']:.4f}, F1={clean['f1']:.4f}, AUC={clean['roc_auc']:.4f} | "
            f"FN={report['fn_summary']['total_fn']}"
        )
        print(f"[ARTIFACTS] Saved under: {out_dir}")
        return report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
