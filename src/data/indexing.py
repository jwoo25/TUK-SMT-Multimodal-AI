"""SMT Multimodal Data Indexing, Single-Pass Multithreaded Parsing, and Zero-Leakage Splitting.

Refactored from ``notebooks/Result1_ResNet50_1DCNN_NoAug.ipynb`` in strict accordance with
``GEMINI.md`` rules:
- 1:1 unique ID mapping with zero-padding mismatch defense
- Single-pass multithreaded JSON ``sensor_sequence`` and annotation parsing
- Strict zero-leakage split:
  * Original Training (41,085) -> Stratified 80:20 -> Train (32,868) / Val (8,217)
  * Original Validation (5,135) -> Sealed Independent Test Set (5,135)
- Hard assertions for 0 duplicate IDs within splits and 0 overlapping IDs across splits
- Train-only ``StandardScaler`` fitting for 5 sensor channels with ``scaler_stats.json`` export
"""

from __future__ import annotations

import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

SENSOR_FEATURES: Tuple[str, ...] = (
    "temperature",
    "humidity",
    "vibration",
    "acceleration",
    "noise",
)
DEFAULT_SENSOR_SEQ_LEN: int = 5
IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png")

# AI-Hub SMT 전수 데이터(46,220쌍) 기준 엄격 분할 기대 건수 (GEMINI.md Section 1)
EXPECTED_FULL_COUNTS: Dict[str, int] = {
    "train": 32868,
    "val": 8217,
    "test": 5135,
}


@dataclass
class DataSplitBundle:
    """Container for zero-leakage data splits and Train-only sensor scaler statistics."""

    train_records: List[Dict[str, Any]]
    val_records: List[Dict[str, Any]]
    test_records: List[Dict[str, Any]]
    sensor_mean: np.ndarray  # shape: (5,), float32
    sensor_std: np.ndarray  # shape: (5,), float32
    scaler: StandardScaler
    duplicate_count: int = 0
    unmatched_json_count: int = 0


def seed_everything(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_yaml_config(config_path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def normalize_sample_id(name: str) -> str:
    """Normalize a filename/stem into a canonical unique ID, defending against zero-padding mismatches.

    Example:
        ``PR_NOR_NB_A_20250902-155347_00993.jpg`` -> ``PR_NOR_NB_A_20250902-155347_993``
        ``PR_NOR_NB_A_20250902-155347_993.json``  -> ``PR_NOR_NB_A_20250902-155347_993``
        ``sample_0000.jpg``                       -> ``sample_0``

    Purely numeric underscore-delimited tokens have leading zeros stripped via ``str(int(tok))``,
    while composite timestamp tokens such as ``20250902-155347`` remain intact.
    """
    stem = Path(name).stem
    parts = stem.split("_")
    norm_parts = [str(int(tok)) if tok.isdigit() else tok for tok in parts]
    return "_".join(norm_parts)


def is_defect_category_name(category_name: str) -> Optional[bool]:
    """Classify a category/label name as defect (``True``), normal (``False``), or unknown (``None``).

    Prefix matching is strictly used instead of substring checks because normal AI-Hub SMT
    categories such as ``정상_납형성불량`` (``category_id=6``) contain ``"불량"`` in their
    defect-type suffix while still representing normal samples.
    """
    cleaned = str(category_name).strip()
    if not cleaned:
        return None
    lowered = cleaned.lower()
    if cleaned.startswith("정상") or lowered.startswith("normal"):
        return False
    if cleaned.startswith("불량") or lowered.startswith("defect"):
        return True
    return None


def is_defect_category(category_id: int, category_name: str = "") -> bool:
    """Determine whether a category represents a defect (불량) or normal (정상).

    Checks category name prefixes first (``정상``/``normal`` -> ``False``,
    ``불량``/``defect`` -> ``True``) so names like ``정상_납형성불량`` are never
    misclassified as defects, then falls back to ``int(category_id) >= 17``.
    """
    by_name = is_defect_category_name(category_name)
    if by_name is not None:
        return by_name
    # Fallback matching AI-Hub convention when category name has no normal/defect prefix (1~16 normal, 17+ defect)
    return int(category_id) >= 17


def detect_phase(file_path: str | Path) -> str:
    """Identify dataset phase ('Training', 'Validation', or 'Other') from directory hierarchy."""
    parts_lower = {p.lower() for p in Path(file_path).parts}
    if "training" in parts_lower:
        return "Training"
    if "validation" in parts_lower:
        return "Validation"
    # Fallback substring check for non-standard directory names
    path_str = str(file_path)
    if "Training" in path_str:
        return "Training"
    if "Validation" in path_str:
        return "Validation"
    return "Other"


def _compute_annotation_area(ann: Dict[str, Any]) -> float:
    """Extract BBox area safely from 'area' field or [x, y, w, h] bbox coordinates."""
    area = ann.get("area")
    if area is not None:
        try:
            return float(area)
        except (TypeError, ValueError):
            pass
    bbox = ann.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        try:
            return max(0.0, float(bbox[2]) * float(bbox[3]))
        except (TypeError, ValueError):
            pass
    return 0.0


def _resolve_image_path(
    json_stem: str,
    json_norm_id: str,
    data: Dict[str, Any],
    exact_image_map: Dict[str, str],
    norm_image_map: Dict[str, str],
) -> Optional[str]:
    """Resolve 1:1 image path for a JSON record with zero-padding mismatch defense.

    Lookup priority:
    1. Exact filename stem match
    2. Zero-padding-normalized stem match
    3. JSON ``images[0]['file_name']`` exact stem match
    4. JSON ``images[0]['file_name']`` zero-padding-normalized stem match
    """
    if json_stem in exact_image_map:
        return exact_image_map[json_stem]
    if json_norm_id in norm_image_map:
        return norm_image_map[json_norm_id]

    images_meta = data.get("images", [])
    if isinstance(images_meta, list) and len(images_meta) > 0:
        file_name = images_meta[0].get("file_name", "")
        if file_name:
            meta_stem = Path(file_name).stem
            if meta_stem in exact_image_map:
                return exact_image_map[meta_stem]
            meta_norm_id = normalize_sample_id(meta_stem)
            if meta_norm_id in norm_image_map:
                return norm_image_map[meta_norm_id]

    return None


def parse_single_json(
    json_path: str,
    exact_image_map: Dict[str, str],
    norm_image_map: Dict[str, str],
    sensor_features: Sequence[str] = SENSOR_FEATURES,
    sensor_seq_len: int = DEFAULT_SENSOR_SEQ_LEN,
) -> Optional[Dict[str, Any]]:
    """Parse a single AI-Hub SMT JSON file once, extracting annotations and (5, T) sensor array.

    Returns ``None`` if the JSON cannot be read or cannot be 1:1 matched to an image file.
    """
    json_stem = Path(json_path).stem
    canonical_id = normalize_sample_id(json_stem)

    # Fast pre-check when exact/normalized stem exists; still open JSON if fallback via
    # images[0]['file_name'] may succeed.
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None

    image_path = _resolve_image_path(
        json_stem=json_stem,
        json_norm_id=canonical_id,
        data=data,
        exact_image_map=exact_image_map,
        norm_image_map=norm_image_map,
    )
    if image_path is None:
        return None

    # Use matched image's canonical ID if JSON stem differed from images[0]['file_name']
    canonical_id = normalize_sample_id(Path(image_path).stem)

    # 1) Parse categories & annotations (checking all multi-BBox annotations)
    cat_map: Dict[int, str] = {
        int(c["id"]): str(c["name"])
        for c in data.get("categories", [])
        if isinstance(c, dict) and "id" in c and "name" in c
    }

    parsed_annotations: List[Dict[str, Any]] = []
    annotations = data.get("annotations", [])
    is_defect = False
    found_valid = False

    if isinstance(annotations, list):
        for ann in annotations:
            if not isinstance(ann, dict) or ann.get("category_id") is None:
                continue
            found_valid = True
            cat_id = int(ann["category_id"])
            cat_name = cat_map.get(cat_id, "")
            ann_is_defect = is_defect_category(cat_id, cat_name)
            if ann_is_defect:
                is_defect = True
            parsed_annotations.append(
                {
                    "category_id": cat_id,
                    "category_name": cat_name,
                    "area": _compute_annotation_area(ann),
                    "is_defect": ann_is_defect,
                }
            )

    if found_valid:
        binary_label = 1 if is_defect else 0
    else:
        # Fallback when annotations are missing: avoid naive `"불량" in json_path`
        # so paths such as `.../정상_납형성불량/...` are not misclassified as defects.
        stem_upper = json_stem.upper()
        if "_DEF_" in stem_upper:
            binary_label = 1
        elif "_NOR_" in stem_upper:
            binary_label = 0
        else:
            binary_label = 0
            for part in reversed(Path(json_path).parts):
                part_flag = is_defect_category_name(Path(part).stem)
                if part_flag is not None:
                    binary_label = 1 if part_flag else 0
                    break

    # 2) Parse sensor_sequence into channels-first shape (C=5, T) with None/missing defense
    num_channels = len(sensor_features)
    sensor_arr = np.zeros((num_channels, sensor_seq_len), dtype=np.float32)
    sensor_data_list = data.get("sensor_data", [])
    if isinstance(sensor_data_list, list) and len(sensor_data_list) > 0:
        first_entry = sensor_data_list[0]
        sensor_seq = first_entry.get("sensor_sequence", []) if isinstance(first_entry, dict) else []
        steps = min(len(sensor_seq), sensor_seq_len)
        for t in range(steps):
            step = sensor_seq[t]
            if not isinstance(step, dict):
                continue
            for c_idx, feat in enumerate(sensor_features):
                val = step.get(feat, 0.0)
                sensor_arr[c_idx, t] = float(val) if val is not None else 0.0

    phase = detect_phase(json_path)

    return {
        "id": canonical_id,
        "raw_id": json_stem,
        "image": image_path,
        "json_path": json_path,
        "sensor": sensor_arr,  # shape: (5, T), float32
        "label": binary_label,
        "binary_label": binary_label,
        "annotations": parsed_annotations,
        "phase": phase,
    }


def verify_no_leakage(
    train_records: Sequence[Dict[str, Any]],
    val_records: Sequence[Dict[str, Any]],
    test_records: Sequence[Dict[str, Any]],
) -> Dict[str, int]:
    """Assert 0 duplicate IDs within each split and 0 overlapping IDs across all splits."""
    tr_ids = [r["id"] for r in train_records]
    va_ids = [r["id"] for r in val_records]
    te_ids = [r["id"] for r in test_records]

    tr_set, va_set, te_set = set(tr_ids), set(va_ids), set(te_ids)

    assert len(tr_set) == len(tr_ids), (
        f"Train 셋 내부 중복 ID 발견: {len(tr_ids) - len(tr_set)}건"
    )
    assert len(va_set) == len(va_ids), (
        f"Val 셋 내부 중복 ID 발견: {len(va_ids) - len(va_set)}건"
    )
    assert len(te_set) == len(te_ids), (
        f"Test 셋 내부 중복 ID 발견: {len(te_ids) - len(te_set)}건"
    )

    tr_va = tr_set & va_set
    tr_te = tr_set & te_set
    va_te = va_set & te_set

    assert len(tr_va) == 0, f"Train-Val 데이터 누수(중복 ID) 발견: {len(tr_va)}건"
    assert len(tr_te) == 0, f"Train-Test 데이터 누수(중복 ID) 발견: {len(tr_te)}건"
    assert len(va_te) == 0, f"Val-Test 데이터 누수(중복 ID) 발견: {len(va_te)}건"

    return {
        "train": len(tr_set),
        "val": len(va_set),
        "test": len(te_set),
        "total": len(tr_set) + len(va_set) + len(te_set),
    }


def fit_sensor_scaler(
    train_records: Sequence[Dict[str, Any]],
    sensor_features: Sequence[str] = SENSOR_FEATURES,
) -> Tuple[StandardScaler, np.ndarray, np.ndarray]:
    """Fit ``StandardScaler`` strictly on Train split sensor arrays of shape ``(C, T)``.

    Val and Test splits must NEVER be passed to this function.
    """
    if len(train_records) == 0:
        raise ValueError("Cannot fit StandardScaler on empty train_records.")

    num_channels = len(sensor_features)
    # Stack (N, C, T) -> transpose (N, T, C) -> reshape (N * T, C)
    stacked = np.stack([r["sensor"] for r in train_records], axis=0)
    if stacked.ndim != 3 or stacked.shape[1] != num_channels:
        raise ValueError(
            f"Expected sensor tensor shape (N, {num_channels}, T), got {stacked.shape}"
        )

    flat_train = np.transpose(stacked, (0, 2, 1)).reshape(-1, num_channels)
    scaler = StandardScaler()
    scaler.fit(flat_train)

    sensor_mean = scaler.mean_.astype(np.float32)
    sensor_std = scaler.scale_.astype(np.float32)
    # Guard against zero std in degenerate constant channels
    sensor_std = np.where(sensor_std < 1e-8, 1.0, sensor_std).astype(np.float32)

    return scaler, sensor_mean, sensor_std


def save_scaler_stats(
    save_path: str | Path,
    sensor_mean: np.ndarray,
    sensor_std: np.ndarray,
    sensor_features: Sequence[str] = SENSOR_FEATURES,
    num_train_samples: Optional[int] = None,
) -> Path:
    """Save Train-only StandardScaler parameters to ``scaler_stats.json``."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "fit_split": "train_only",
        "features": list(sensor_features),
        "mean": [float(x) for x in sensor_mean],
        "std": [float(x) for x in sensor_std],
    }
    if num_train_samples is not None:
        payload["num_train_samples"] = int(num_train_samples)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return out_path


def load_scaler_stats(load_path: str | Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load Train-only StandardScaler parameters from ``scaler_stats.json``."""
    with open(load_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    mean = np.asarray(payload["mean"], dtype=np.float32)
    std = np.asarray(payload["std"], dtype=np.float32)
    return mean, std, payload


def _discover_files(data_dir: Path) -> Tuple[List[str], List[str]]:
    """Recursively discover image and JSON files under ``data_dir`` in deterministic sorted order."""
    image_paths: List[str] = []
    json_paths: List[str] = []

    for root, _, files in os.walk(data_dir):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            full_path = os.path.join(root, fname)
            if ext in IMAGE_EXTENSIONS:
                image_paths.append(full_path)
            elif ext == ".json":
                json_paths.append(full_path)

    image_paths.sort()
    json_paths.sort()
    return image_paths, json_paths


def load_and_split_metadata(
    data_dir: str | Path,
    seed: int = 42,
    val_ratio: float = 0.2,
    sensor_features: Sequence[str] = SENSOR_FEATURES,
    sensor_seq_len: int = DEFAULT_SENSOR_SEQ_LEN,
    max_workers: int = 8,
    output_dir: Optional[str | Path] = None,
    strict_full_counts: bool = False,
    show_progress: bool = True,
) -> DataSplitBundle:
    """Scan ``data_dir``, parse JSONs once in parallel, deduplicate, split without leakage, and fit scaler.

    Split protocol (GEMINI.md Section 1):
    - Original ``Training`` directory (41,085 pairs) -> Stratified 80:20 -> Train (32,868) / Val (8,217)
    - Original ``Validation`` directory (5,135 pairs) -> Sealed independent Test Set (5,135)
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"데이터 경로가 존재하지 않습니다: {data_path}")

    all_images, all_jsons = _discover_files(data_path)
    if len(all_images) == 0 or len(all_jsons) == 0:
        raise RuntimeError(
            f"이미지({len(all_images)}장) 또는 JSON({len(all_jsons)}개) 파일이 부족합니다. "
            f"경로를 확인하세요: {data_path}"
        )

    # Build exact and zero-padding-normalized image lookup tables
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
    unmatched_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        iterator = executor.map(_worker, all_jsons)
        if show_progress:
            iterator = tqdm(iterator, total=len(all_jsons), desc="JSON 단일 파싱")
        for res in iterator:
            if res is None:
                unmatched_count += 1
            else:
                raw_records.append(res)

    # Deduplicate by canonical ID to prevent duplicate-folder leakage
    seen_ids = set()
    records: List[Dict[str, Any]] = []
    for rec in raw_records:
        if rec["id"] not in seen_ids:
            seen_ids.add(rec["id"])
            records.append(rec)
    duplicate_count = len(raw_records) - len(records)

    # Deterministic ordering before splitting
    records.sort(key=lambda r: r["id"])

    train_pool = [r for r in records if r["phase"] == "Training"]
    test_records = [r for r in records if r["phase"] == "Validation"]

    if len(train_pool) == 0 or len(test_records) == 0:
        raise RuntimeError(
            f"데이터 분할 실패 (Training: {len(train_pool)}개, Validation/Test: {len(test_records)}개). "
            "Training 및 Validation 디렉토리 구조를 확인하세요."
        )

    pool_labels = [r["binary_label"] for r in train_pool]
    train_records, val_records = train_test_split(
        train_pool,
        test_size=val_ratio,
        random_state=seed,
        stratify=pool_labels,
    )

    # Hard assertion: zero duplicate IDs within splits and zero overlap across splits
    counts = verify_no_leakage(train_records, val_records, test_records)

    if strict_full_counts:
        assert counts["train"] == EXPECTED_FULL_COUNTS["train"], (
            f"Expected Train={EXPECTED_FULL_COUNTS['train']}, got {counts['train']}"
        )
        assert counts["val"] == EXPECTED_FULL_COUNTS["val"], (
            f"Expected Val={EXPECTED_FULL_COUNTS['val']}, got {counts['val']}"
        )
        assert counts["test"] == EXPECTED_FULL_COUNTS["test"], (
            f"Expected Test={EXPECTED_FULL_COUNTS['test']}, got {counts['test']}"
        )

    # Fit StandardScaler strictly on Train records only
    scaler, sensor_mean, sensor_std = fit_sensor_scaler(
        train_records=train_records,
        sensor_features=sensor_features,
    )

    if output_dir is not None:
        save_scaler_stats(
            save_path=Path(output_dir) / "scaler_stats.json",
            sensor_mean=sensor_mean,
            sensor_std=sensor_std,
            sensor_features=sensor_features,
            num_train_samples=len(train_records),
        )

    return DataSplitBundle(
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
        sensor_mean=sensor_mean,
        sensor_std=sensor_std,
        scaler=scaler,
        duplicate_count=duplicate_count,
        unmatched_json_count=unmatched_count,
    )


def _print_split_summary(bundle: DataSplitBundle, sensor_features: Sequence[str] = SENSOR_FEATURES) -> None:
    """Print human-readable split integrity and Train-only scaler summary."""
    print("\n[데이터셋 엄격 분할 결과 (중복 ID 0건 / 누수 0건 검증 완료)]")
    for name, recs in [
        ("Train", bundle.train_records),
        ("Val", bundle.val_records),
        ("Test(봉인)", bundle.test_records),
    ]:
        n_def = sum(r["binary_label"] for r in recs)
        n_nor = len(recs) - n_def
        print(f"  - {name:<10}: 총 {len(recs):,}개 (정상: {n_nor:,}개 / 불량: {n_def:,}개)")
    if bundle.duplicate_count > 0:
        print(f"  - 중복 제거 샘플: {bundle.duplicate_count:,}건")
    if bundle.unmatched_json_count > 0:
        print(f"  - 매칭 실패/손상 JSON: {bundle.unmatched_json_count:,}건")

    print("\n[센서 StandardScaler 통계 (Train 기준)]")
    for feat, m, s in zip(sensor_features, bundle.sensor_mean, bundle.sensor_std):
        print(f"  - {feat:<13}: mean = {m:8.4f}, std = {s:8.4f}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SMT Multimodal Dataset Indexing, Zero-Leakage Splitting, and Train-Only Scaler Fitting"
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="YAML 설정 파일 경로")
    parser.add_argument("--data_dir", type=str, default=None, help="데이터셋 루트 경로")
    parser.add_argument("--output_dir", type=str, default=None, help="scaler_stats.json 저장 경로")
    parser.add_argument("--seed", type=int, default=None, help="난수 시드 (기본: 42)")
    parser.add_argument("--val_ratio", type=float, default=None, help="Validation 비율 (기본: 0.2)")
    parser.add_argument("--parse_workers", type=int, default=None, help="JSON 파싱 스레드 수")
    parser.add_argument(
        "--strict_full_counts",
        action="store_true",
        help="AI-Hub 전수 데이터 분할 건수(32,868 / 8,217 / 5,135) 엄격 검증 활성화",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = load_yaml_config(args.config) if os.path.exists(args.config) else {}

    data_dir = args.data_dir or cfg.get("paths", {}).get("data_dir", "data/smt_data")
    output_dir = args.output_dir or cfg.get("paths", {}).get("output_dir", "outputs")
    seed = args.seed if args.seed is not None else cfg.get("train", {}).get("seed", 42)
    val_ratio = args.val_ratio if args.val_ratio is not None else cfg.get("data", {}).get("val_ratio", 0.2)
    parse_workers = (
        args.parse_workers
        if args.parse_workers is not None
        else cfg.get("data", {}).get("parse_workers", 8)
    )
    sensor_seq_len = cfg.get("data", {}).get("sensor_seq_len", DEFAULT_SENSOR_SEQ_LEN)

    seed_everything(seed)
    bundle = load_and_split_metadata(
        data_dir=data_dir,
        seed=seed,
        val_ratio=val_ratio,
        sensor_seq_len=sensor_seq_len,
        max_workers=parse_workers,
        output_dir=output_dir,
        strict_full_counts=args.strict_full_counts,
    )
    _print_split_summary(bundle)


if __name__ == "__main__":
    main()
