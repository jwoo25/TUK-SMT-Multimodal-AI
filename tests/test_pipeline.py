"""Offline unit & dry-run tests for the SMT Multimodal Data Pipeline.

Runs completely without the real 6GB AI-Hub dataset by synthesizing realistic AI-Hub SMT
directory structures, PCB images, and JSON annotation/sensor files in a temporary directory.

Usage:
    pytest tests/test_pipeline.py -v
    python -m tests.test_pipeline --dry_run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from src.data.augment import (
    RandomRightAngleRotation,
    SMTSensorAugment,
    add_augmentation_args,
    build_image_transform,
    build_sensor_transform,
)
from src.data.dataset import (
    SMTMultimodalDataset,
    add_task_args,
    create_dataloaders,
    resolve_representative_category_id,
)
from src.data.indexing import (
    SENSOR_FEATURES,
    is_defect_category,
    is_defect_category_name,
    load_and_split_metadata,
    load_scaler_stats,
    load_yaml_config,
    normalize_sample_id,
    parse_single_json,
    seed_everything,
    verify_no_leakage,
)
from src.data.inspect_classes import inspect_class_distribution

REPO_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_CATEGORIES = [
    {"id": 1, "name": "정상_미납"},
    {"id": 2, "name": "정상_납부족"},
    {"id": 17, "name": "불량_미납"},
    {"id": 18, "name": "불량_납부족"},
    {"id": 19, "name": "불량_납쇼트"},
]


def _make_sensor_sequence(
    base_offset: float,
    seq_len: int = 5,
    defect_flag: int = 0,
    include_none: bool = False,
) -> List[Dict[str, Any]]:
    seq = []
    for t in range(seq_len):
        step = {
            "timestamp": f"2025-09-02 15:53:{47 + t:02d}",
            "temperature": None if (include_none and t == 0) else round(24.0 + base_offset + 0.1 * t, 4),
            "humidity": round(52.0 + base_offset + 0.2 * t, 4),
            "vibration": round(0.30 + 0.01 * base_offset + 0.005 * t, 4),
            "acceleration": round(0.02 + 0.001 * base_offset + 0.0005 * t, 4),
            "noise": round(68.0 + base_offset + 0.3 * t, 4),
            "defect_detected": defect_flag,
        }
        seq.append(step)
    return seq


def _write_synthetic_sample(
    img_path: Path,
    json_path: Path,
    annotations: List[Dict[str, Any]],
    sensor_seq: List[Dict[str, Any]],
    rng: np.random.Generator,
    img_size: int = 64,
) -> None:
    img_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    arr = rng.integers(0, 256, size=(img_size, img_size, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(img_path, format="JPEG")

    payload = {
        "categories": SAMPLE_CATEGORIES,
        "images": [
            {
                "id": 1,
                "width": img_size,
                "height": img_size,
                "file_name": img_path.name,
            }
        ],
        "annotations": annotations,
        "sensor_data": [
            {
                "image_id": 1,
                "sensor_sequence": sensor_seq,
            }
        ],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def build_synthetic_smt_dataset(
    root: Path,
    n_train_pool: int = 40,
    n_test: int = 10,
    seq_len: int = 5,
    test_sensor_offset: float = 0.0,
) -> Path:
    """Create a realistic synthetic AI-Hub SMT dataset with multi-BBox, zero-padding mismatch, and duplicates."""
    rng = np.random.default_rng(42)

    train_img_dir = root / "Training" / "01.원천데이터"
    train_lbl_dir = root / "Training" / "02.라벨링데이터"
    train_dup_dir = root / "Training" / "02.라벨링데이터_복사본"
    val_img_dir = root / "Validation" / "01.원천데이터"
    val_lbl_dir = root / "Validation" / "02.라벨링데이터"

    for i in range(n_train_pool):
        is_defect = (i % 2 == 1)
        prefix = "PR_DEF_NB_A_20250902-155347" if is_defect else "PR_NOR_NB_A_20250902-155347"

        # Inject zero-padding mismatch on selected samples
        if i == 0:
            img_name = f"{prefix}_{i + 1:05d}.jpg"
            json_name = f"{prefix}_{i + 1}.json"  # unpadded JSON vs 5-digit padded JPG
        elif i == 1:
            img_name = f"{prefix}_{i + 1}.jpg"  # unpadded JPG vs 5-digit padded JSON
            json_name = f"{prefix}_{i + 1:05d}.json"
        else:
            img_name = f"{prefix}_{i + 1:05d}.jpg"
            json_name = f"{prefix}_{i + 1:05d}.json"

        # Varied single-BBox & multi-BBox annotations
        if not is_defect:
            if i % 4 == 0:
                anns = [
                    {"id": 1, "category_id": 1, "area": 100.0, "bbox": [5, 5, 10, 10]},
                    {"id": 2, "category_id": 2, "area": 250.0, "bbox": [10, 10, 25, 10]},
                ]
            else:
                anns = [{"id": 1, "category_id": 1, "area": 120.0, "bbox": [5, 5, 12, 10]}]
        else:
            if i % 6 == 1:
                # Mixed normal + defect multi-BBox (defect must win Priority 1)
                anns = [
                    {"id": 1, "category_id": 1, "area": 500.0, "bbox": [0, 0, 25, 20]},
                    {"id": 2, "category_id": 1, "area": 500.0, "bbox": [0, 0, 25, 20]},
                    {"id": 3, "category_id": 18, "area": 80.0, "bbox": [10, 10, 8, 10]},
                ]
            elif i % 6 == 3:
                # Multiple defect classes (19 appears twice -> must win Priority 2)
                anns = [
                    {"id": 1, "category_id": 17, "area": 300.0, "bbox": [0, 0, 30, 10]},
                    {"id": 2, "category_id": 19, "area": 50.0, "bbox": [5, 5, 5, 10]},
                    {"id": 3, "category_id": 19, "area": 60.0, "bbox": [15, 15, 6, 10]},
                ]
            else:
                anns = [{"id": 1, "category_id": 17, "area": 150.0, "bbox": [5, 5, 15, 10]}]

        sensor_seq = _make_sensor_sequence(
            base_offset=float(i % 5) * 0.5,
            seq_len=seq_len,
            defect_flag=int(is_defect),
            include_none=(i == 2),
        )
        _write_synthetic_sample(
            img_path=train_img_dir / img_name,
            json_path=train_lbl_dir / json_name,
            annotations=anns,
            sensor_seq=sensor_seq,
            rng=rng,
        )

        # Inject duplicate JSON in another folder with different zero-padding for i == 0
        if i == 0:
            dup_json_path = train_dup_dir / f"{prefix}_{i + 1:06d}.json"
            dup_json_path.parent.mkdir(parents=True, exist_ok=True)
            dup_json_path.write_text((train_lbl_dir / json_name).read_text(encoding="utf-8"), encoding="utf-8")

    # Sealed Validation directory (-> independent Test Set)
    for j in range(n_test):
        is_defect = (j % 2 == 1)
        prefix = "PR_DEF_NB_B_20250903-101010" if is_defect else "PR_NOR_NB_B_20250903-101010"
        img_name = f"{prefix}_{j + 1:05d}.jpg"
        json_name = f"{prefix}_{j + 1:05d}.json"
        anns = [{"id": 1, "category_id": 18 if is_defect else 2, "area": 140.0, "bbox": [5, 5, 14, 10]}]
        sensor_seq = _make_sensor_sequence(
            base_offset=test_sensor_offset + float(j),
            seq_len=seq_len,
            defect_flag=int(is_defect),
        )
        _write_synthetic_sample(
            img_path=val_img_dir / img_name,
            json_path=val_lbl_dir / json_name,
            annotations=anns,
            sensor_seq=sensor_seq,
            rng=rng,
        )

    return root


# =====================================================================
# 1. Config & ID Normalization Tests
# =====================================================================
def test_default_yaml_config() -> None:
    cfg = load_yaml_config(REPO_ROOT / "configs" / "default.yaml")
    assert cfg["train"]["batch_size"] == 128
    assert cfg["data"]["image_size"] == 224
    assert float(cfg["train"]["lr"]) == pytest.approx(3e-4)
    assert cfg["train"]["seed"] == 42
    assert len(cfg["data"]["sensor_features"]) == 5
    assert tuple(cfg["data"]["sensor_features"]) == SENSOR_FEATURES
    assert not str(cfg["paths"]["data_dir"]).startswith("/content")
    assert not str(cfg["paths"]["output_dir"]).startswith("/content")


def test_normalize_sample_id_zero_padding_defense() -> None:
    id1 = normalize_sample_id("PR_NOR_NB_A_20250902-155347_00993.jpg")
    id2 = normalize_sample_id("PR_NOR_NB_A_20250902-155347_993.json")
    id3 = normalize_sample_id("/some/dir/PR_NOR_NB_A_20250902-155347_0000993.JSON")
    assert id1 == id2 == id3 == "PR_NOR_NB_A_20250902-155347_993"
    assert normalize_sample_id("sample_0000.jpg") == "sample_0"


# =====================================================================
# 2. Indexing, Deduplication, Leakage & Train-Only StandardScaler Tests
# =====================================================================
def test_indexing_zero_padding_dedup_and_leakage_guards(tmp_path: Path) -> None:
    data_dir = build_synthetic_smt_dataset(tmp_path / "smt_data", n_train_pool=40, n_test=10)
    out_dir = tmp_path / "outputs"

    bundle = load_and_split_metadata(
        data_dir=data_dir,
        seed=42,
        val_ratio=0.2,
        sensor_seq_len=5,
        max_workers=4,
        output_dir=out_dir,
        show_progress=False,
    )

    # 40 Training -> 32 Train / 8 Val; 10 Validation -> 10 Sealed Test
    assert len(bundle.train_records) == 32
    assert len(bundle.val_records) == 8
    assert len(bundle.test_records) == 10
    # Duplicate zero-padded JSON in 02.라벨링데이터_복사본 must be deduplicated
    assert bundle.duplicate_count == 1
    assert bundle.unmatched_json_count == 0

    counts = verify_no_leakage(bundle.train_records, bundle.val_records, bundle.test_records)
    assert counts == {"train": 32, "val": 8, "test": 10, "total": 50}

    # Verify leakage assertion triggers when overlap is artificially introduced
    leaked_val = bundle.val_records + [bundle.train_records[0]]
    with pytest.raises(AssertionError, match="누수|중복"):
        verify_no_leakage(bundle.train_records, leaked_val, bundle.test_records)

    # Verify intra-split duplicate assertion triggers
    dup_train = bundle.train_records + [bundle.train_records[0]]
    with pytest.raises(AssertionError, match="중복"):
        verify_no_leakage(dup_train, bundle.val_records, bundle.test_records)


def test_standard_scaler_train_only_fit(tmp_path: Path) -> None:
    """Prove StandardScaler is fit STRICTLY on Train split and unaffected by Val/Test outliers."""
    data_dir = build_synthetic_smt_dataset(
        tmp_path / "smt_data",
        n_train_pool=40,
        n_test=10,
        test_sensor_offset=10000.0,  # extreme shift in sealed Test split
    )
    out_dir = tmp_path / "outputs"

    bundle = load_and_split_metadata(
        data_dir=data_dir,
        seed=42,
        val_ratio=0.2,
        sensor_seq_len=5,
        max_workers=4,
        output_dir=out_dir,
        show_progress=False,
    )

    # Manual ground-truth mean/std computed strictly on train_records only
    train_stack = np.stack([r["sensor"] for r in bundle.train_records], axis=0)  # (N, 5, 5)
    expected_mean = train_stack.mean(axis=(0, 2)).astype(np.float32)
    expected_std = train_stack.std(axis=(0, 2)).astype(np.float32)

    np.testing.assert_allclose(bundle.sensor_mean, expected_mean, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(bundle.sensor_std, expected_std, rtol=1e-5, atol=1e-5)
    # Test offset of +10000 must NOT leak into scaler mean
    assert bundle.sensor_mean[0] < 100.0

    # Verify scaler_stats.json persistence and round-trip loading
    stats_path = out_dir / "scaler_stats.json"
    assert stats_path.exists()
    loaded_mean, loaded_std, payload = load_scaler_stats(stats_path)
    assert payload["fit_split"] == "train_only"
    assert payload["num_train_samples"] == len(bundle.train_records)
    np.testing.assert_allclose(loaded_mean, bundle.sensor_mean, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(loaded_std, bundle.sensor_std, rtol=1e-6, atol=1e-6)


# =====================================================================
# 3. Class Inspection & Multi-BBox Representative Label Rules Tests
# =====================================================================
def test_multi_bbox_representative_label_rules() -> None:
    # Priority 1: Defect beats Normal even when Normal has higher count & larger area
    anns_p1 = [
        {"category_id": 1, "category_name": "정상_미납", "area": 900.0, "is_defect": False},
        {"category_id": 1, "category_name": "정상_미납", "area": 900.0, "is_defect": False},
        {"category_id": 18, "category_name": "불량_납부족", "area": 10.0, "is_defect": True},
    ]
    assert resolve_representative_category_id(anns_p1) == 18

    # Priority 2: Highest frequency defect wins
    anns_p2 = [
        {"category_id": 17, "category_name": "불량_미납", "area": 1000.0, "is_defect": True},
        {"category_id": 19, "category_name": "불량_납쇼트", "area": 10.0, "is_defect": True},
        {"category_id": 19, "category_name": "불량_납쇼트", "area": 10.0, "is_defect": True},
    ]
    assert resolve_representative_category_id(anns_p2) == 19

    # Priority 3: Tied frequency -> largest cumulative BBox area wins
    anns_p3 = [
        {"category_id": 17, "category_name": "불량_미납", "area": 50.0, "is_defect": True},
        {"category_id": 19, "category_name": "불량_납쇼트", "area": 200.0, "is_defect": True},
    ]
    assert resolve_representative_category_id(anns_p3) == 19

    # Priority 4: Tied frequency & area -> smallest category_id deterministically wins
    anns_p4 = [
        {"category_id": 19, "category_name": "불량_납쇼트", "area": 100.0, "is_defect": True},
        {"category_id": 17, "category_name": "불량_미납", "area": 100.0, "is_defect": True},
    ]
    assert resolve_representative_category_id(anns_p4) == 17


def test_inspect_classes_outputs_csv_and_class_map(tmp_path: Path) -> None:
    data_dir = build_synthetic_smt_dataset(tmp_path / "smt_data", n_train_pool=40, n_test=10)
    csv_path = tmp_path / "outputs" / "class_distribution.csv"
    map_path = tmp_path / "configs" / "class_map.json"

    df, class_map = inspect_class_distribution(
        data_dir=data_dir,
        output_csv=csv_path,
        class_map_path=map_path,
        max_workers=4,
        show_progress=False,
    )

    assert csv_path.exists()
    assert map_path.exists()

    reloaded_df = pd.read_csv(csv_path)
    assert len(reloaded_df) == class_map["num_classes"] == 5
    assert class_map["num_normal_classes"] == 2
    assert class_map["num_defect_classes"] == 3
    assert class_map["summary"]["total_unique_samples"] == 50
    assert class_map["summary"]["duplicate_samples_skipped"] == 1
    assert class_map["summary"]["multi_bbox_samples"] > 0
    assert class_map["summary"]["multi_bbox_ratio_pct"] > 0.0
    assert class_map["summary"]["mixed_normal_defect_samples"] > 0


def test_normal_defect_classification_solder_forming_normal(tmp_path: Path) -> None:
    """Regression test: category_id=6 '정상_납형성불량' contains '불량' but MUST be classified as normal."""
    base_types = [
        "미납",
        "납부족",
        "납쇼트",
        "납볼",
        "납좌표밀림",
        "납형성불량",  # category_id=6 (normal) / category_id=22 (defect)
        "냉납",
        "밀림",
        "쇼트",
        "오삽",
        "미삽",
        "역삽",
        "뒤집힘",
        "일어섬",
        "납금감/핀홀",
        "납고드름",
    ]
    full_32_categories = [
        {"id": i + 1, "name": f"정상_{t}"} for i, t in enumerate(base_types)
    ] + [
        {"id": i + 17, "name": f"불량_{t}"} for i, t in enumerate(base_types)
    ]

    # 1) Direct prefix-based helper & ID fallback checks
    assert is_defect_category_name("정상_납형성불량") is False
    assert is_defect_category_name("  정상_납형성불량  ") is False
    assert is_defect_category_name("불량_납형성불량") is True
    assert is_defect_category_name("Normal (0)") is False
    assert is_defect_category_name("normal_solder_defect") is False
    assert is_defect_category_name("Defect (1)") is True
    assert is_defect_category_name("category_6") is None
    assert is_defect_category_name("") is None

    assert is_defect_category(6, "정상_납형성불량") is False
    assert is_defect_category(22, "불량_납형성불량") is True
    assert is_defect_category(6, "") is False
    assert is_defect_category(6, "category_6") is False
    assert is_defect_category(17, "") is True
    assert is_defect_category(17, "category_17") is True

    for cat in full_32_categories:
        expected_defect = cat["id"] >= 17
        assert is_defect_category(cat["id"], cat["name"]) is expected_defect, (
            f"Misclassified category_id={cat['id']} ({cat['name']})"
        )

    # 2) dataset.py resolve_representative_category_id without precomputed 'is_defect'
    # 정상_납형성불량 (id=6) must NOT hijack Priority 1 (Defect-First) over normal id=1
    anns_all_normal = [
        {"category_id": 1, "category_name": "정상_미납", "area": 120.0},
        {"category_id": 1, "category_name": "정상_미납", "area": 120.0},
        {"category_id": 6, "category_name": "정상_납형성불량", "area": 100.0},
    ]
    assert resolve_representative_category_id(anns_all_normal) == 1

    # Real defect (id=18) MUST beat 정상_납형성불량 (id=6) even with smaller area/count
    anns_normal6_and_defect18 = [
        {"category_id": 6, "category_name": "정상_납형성불량", "area": 900.0},
        {"category_id": 6, "category_name": "정상_납형성불량", "area": 900.0},
        {"category_id": 18, "category_name": "불량_납부족", "area": 20.0},
    ]
    assert resolve_representative_category_id(anns_normal6_and_defect18) == 18

    # Real defect 불량_납형성불량 (id=22) MUST beat 정상_납형성불량 (id=6)
    anns_normal6_and_defect22 = [
        {"category_id": 6, "category_name": "정상_납형성불량", "area": 800.0},
        {"category_id": 22, "category_name": "불량_납형성불량", "area": 40.0},
    ]
    assert resolve_representative_category_id(anns_normal6_and_defect22) == 22

    # 3) End-to-end inspect_classes.py & indexing.py across all 32 AI-Hub categories (16 normal / 16 defect)
    rng = np.random.default_rng(123)
    ds_root = tmp_path / "smt_32cls"
    train_img_dir = ds_root / "Training" / "01.원천데이터"
    train_lbl_dir = ds_root / "Training" / "02.라벨링데이터"
    val_img_dir = ds_root / "Validation" / "01.원천데이터"
    val_lbl_dir = ds_root / "Validation" / "02.라벨링데이터"

    for split_idx, (img_dir, lbl_dir, tag) in enumerate(
        [(train_img_dir, train_lbl_dir, "A"), (val_img_dir, val_lbl_dir, "B")]
    ):
        for cat in full_32_categories:
            cid = cat["id"]
            is_def = cid >= 17
            prefix = f"PR_{'DEF' if is_def else 'NOR'}_NB_{tag}_20250902-155347"
            img_path = img_dir / f"{prefix}_{cid:05d}.jpg"
            json_path = lbl_dir / f"{prefix}_{cid:05d}.json"
            img_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.parent.mkdir(parents=True, exist_ok=True)

            arr = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(img_path, format="JPEG")
            payload = {
                "categories": full_32_categories,
                "images": [{"id": 1, "width": 32, "height": 32, "file_name": img_path.name}],
                "annotations": [{"id": 1, "category_id": cid, "area": 100.0, "bbox": [2, 2, 10, 10]}],
                "sensor_data": [
                    {
                        "image_id": 1,
                        "sensor_sequence": _make_sensor_sequence(base_offset=float(split_idx), defect_flag=int(is_def)),
                    }
                ],
            }
            json_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    csv_path = tmp_path / "outputs_32cls" / "class_distribution.csv"
    map_path = tmp_path / "configs_32cls" / "class_map.json"
    df, class_map = inspect_class_distribution(
        data_dir=ds_root,
        output_csv=csv_path,
        class_map_path=map_path,
        max_workers=4,
        show_progress=False,
    )

    assert class_map["num_classes"] == 32
    assert class_map["num_normal_classes"] == 16
    assert class_map["num_defect_classes"] == 16
    assert class_map["normal_category_ids"] == list(range(1, 17))
    assert class_map["defect_category_ids"] == list(range(17, 33))
    assert 6 in class_map["normal_category_ids"]
    assert 6 not in class_map["defect_category_ids"]
    assert 22 in class_map["defect_category_ids"]

    row_6 = df[df["category_id"] == 6].iloc[0]
    assert row_6["category_name"] == "정상_납형성불량"
    assert row_6["status"] == "normal"
    row_22 = df[df["category_id"] == 22].iloc[0]
    assert row_22["category_name"] == "불량_납형성불량"
    assert row_22["status"] == "defect"

    # Verify indexing.py binary labels for category_id=6 (normal -> 0) and category_id=22 (defect -> 1)
    bundle = load_and_split_metadata(
        data_dir=ds_root,
        seed=42,
        val_ratio=0.25,
        sensor_seq_len=5,
        max_workers=4,
        show_progress=False,
    )
    all_recs = bundle.train_records + bundle.val_records + bundle.test_records
    recs_cid6 = [r for r in all_recs if r["annotations"][0]["category_id"] == 6]
    recs_cid22 = [r for r in all_recs if r["annotations"][0]["category_id"] == 22]
    assert len(recs_cid6) == 2 and all(r["binary_label"] == 0 and not r["annotations"][0]["is_defect"] for r in recs_cid6)
    assert len(recs_cid22) == 2 and all(r["binary_label"] == 1 and r["annotations"][0]["is_defect"] for r in recs_cid22)

    # 4) parse_single_json fallback when annotations are empty under a '정상_납형성불량' folder
    fb_normal_img = tmp_path / "fallback" / "정상_납형성불량" / "sample_0001.jpg"
    fb_normal_json = tmp_path / "fallback" / "정상_납형성불량" / "sample_0001.json"
    fb_defect_img = tmp_path / "fallback" / "불량_납형성불량" / "sample_0002.jpg"
    fb_defect_json = tmp_path / "fallback" / "불량_납형성불량" / "sample_0002.json"
    for p_img, p_json in [(fb_normal_img, fb_normal_json), (fb_defect_img, fb_defect_json)]:
        p_img.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(p_img, format="JPEG")
        p_json.write_text(
            json.dumps({"images": [{"file_name": p_img.name}], "annotations": [], "sensor_data": []}),
            encoding="utf-8",
        )
    exact_map = {"sample_0001": str(fb_normal_img), "sample_0002": str(fb_defect_img)}
    norm_map = {normalize_sample_id(k): v for k, v in exact_map.items()}
    rec_fb_normal = parse_single_json(str(fb_normal_json), exact_map, norm_map)
    rec_fb_defect = parse_single_json(str(fb_defect_json), exact_map, norm_map)
    assert rec_fb_normal is not None and rec_fb_normal["binary_label"] == 0
    assert rec_fb_defect is not None and rec_fb_defect["binary_label"] == 1

    # 5) Verify evaluate.py & train.py helpers also treat '정상_납형성불량' as normal
    import evaluate as eval_mod
    import train as train_mod

    class_names_32 = [class_map["idx_to_name"][str(i)] for i in range(32)]
    defect_indices_with_map = eval_mod._resolve_defect_class_indices(
        task="multiclass", num_classes=32, class_names=class_names_32, class_map=class_map
    )
    defect_indices_name_only = eval_mod._resolve_defect_class_indices(
        task="multiclass", num_classes=32, class_names=class_names_32, class_map=None
    )
    assert defect_indices_with_map == set(range(16, 32))
    assert defect_indices_name_only == set(range(16, 32))
    assert 5 not in defect_indices_with_map  # idx 5 -> category_id=6 ('정상_납형성불량')
    assert 5 not in defect_indices_name_only

    cm_labels_with_map = train_mod._build_ascii_cm_labels(class_names_32, class_map=class_map)
    cm_labels_name_only = train_mod._build_ascii_cm_labels(class_names_32, class_map=None)
    assert cm_labels_with_map[5] == "C5 (NOR#6)"
    assert cm_labels_with_map[21] == "C21 (DEF#22)"
    assert cm_labels_name_only[5] == "Class 5 (NOR)"
    assert cm_labels_name_only[21] == "Class 21 (DEF)"


# =====================================================================
# 4. Dataset Tensor Shapes (B, 3, 224, 224) & (B, 5, T) Tests
# =====================================================================
@pytest.mark.parametrize("seq_len", [5, 8])
def test_dataset_and_dataloader_shapes_binary_and_multiclass(tmp_path: Path, seq_len: int) -> None:
    seed_everything(42)
    data_dir = build_synthetic_smt_dataset(
        tmp_path / f"smt_data_T{seq_len}",
        n_train_pool=32,
        n_test=8,
        seq_len=seq_len,
    )
    out_dir = tmp_path / f"outputs_T{seq_len}"
    map_path = tmp_path / f"configs_T{seq_len}" / "class_map.json"

    inspect_class_distribution(
        data_dir=data_dir,
        output_csv=out_dir / "class_distribution.csv",
        class_map_path=map_path,
        max_workers=4,
        show_progress=False,
    )
    bundle = load_and_split_metadata(
        data_dir=data_dir,
        seed=42,
        val_ratio=0.25,
        sensor_seq_len=seq_len,
        max_workers=4,
        output_dir=out_dir,
        show_progress=False,
    )

    # Verify missing class_map.json raises FileNotFoundError for multiclass (never hardcoded)
    with pytest.raises(FileNotFoundError):
        SMTMultimodalDataset(
            bundle.train_records,
            bundle.sensor_mean,
            bundle.sensor_std,
            task="multiclass",
            class_map_path=tmp_path / "does_not_exist.json",
        )

    for task in ("binary", "multiclass"):
        train_loader, val_loader, test_loader = create_dataloaders(
            train_records=bundle.train_records,
            val_records=bundle.val_records,
            test_records=bundle.test_records,
            sensor_mean=bundle.sensor_mean,
            sensor_std=bundle.sensor_std,
            task=task,
            class_map_path=map_path if task == "multiclass" else None,
            batch_size=8,
            image_size=224,
            use_aug=True,
            num_workers=0,
        )

        for loader in (train_loader, val_loader, test_loader):
            imgs, sensors, labels = next(iter(loader))
            bsz = imgs.shape[0]
            assert imgs.shape == (bsz, 3, 224, 224)
            assert imgs.dtype == torch.float32
            assert torch.isfinite(imgs).all()

            assert sensors.shape == (bsz, 5, seq_len)
            assert sensors.dtype == torch.float32
            assert torch.isfinite(sensors).all()

            assert labels.shape == (bsz,)
            assert labels.dtype == torch.long
            if task == "binary":
                assert set(labels.tolist()).issubset({0, 1})
            else:
                num_classes = loader.dataset.num_classes
                assert labels.min().item() >= 0
                assert labels.max().item() < num_classes


# =====================================================================
# 5. SMT Domain-Specific Augmentation & Guardrail Tests
# =====================================================================
def test_smt_augmentation_rules_and_forbidden_checks() -> None:
    seed_everything(42)

    # 1) Check exact allowed ops when is_train=True and use_aug=True
    tf_aug = build_image_transform(image_size=224, is_train=True, use_aug=True)
    forbidden_types = (
        transforms.RandomCrop,
        transforms.RandomResizedCrop,
        transforms.RandomRotation,
        transforms.RandomAffine,
        transforms.RandomPerspective,
    )
    has_right_angle = False
    for op in tf_aug.transforms:
        assert not isinstance(op, forbidden_types), f"금지 증강 포함됨: {op}"
        if isinstance(op, RandomRightAngleRotation):
            has_right_angle = True
        if isinstance(op, transforms.RandomApply):
            for inner in op.transforms:
                if isinstance(inner, transforms.ColorJitter):
                    assert inner.saturation is None, "Hue/Saturation 왜곡 금지 위반 (saturation)"
                    assert inner.hue is None, "Hue/Saturation 왜곡 금지 위반 (hue)"
    assert has_right_angle, "0/90/180/270 직각 회전 증강 누락"

    # 2) Guardrail: >10% brightness/contrast must raise ValueError
    with pytest.raises(ValueError, match="GEMINI.md"):
        build_image_transform(is_train=True, use_aug=True, aug_config={"brightness": 0.3})

    # 3) Val/Test MUST ignore use_aug=True (strictly deterministic)
    dummy_img = Image.fromarray(np.random.default_rng(7).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    tf_val = build_image_transform(image_size=224, is_train=False, use_aug=True)
    out_v1 = tf_val(dummy_img)
    out_v2 = tf_val(dummy_img)
    assert out_v1.shape == (3, 224, 224)
    assert torch.equal(out_v1, out_v2)

    # 4) Sensor augmentation: preserves temporal monotonicity under pure amplitude scaling (NO Time Shuffle)
    monotonic_sensor = np.tile(np.arange(1.0, 6.0, dtype=np.float32), (5, 1))  # (5, 5)
    scale_only_aug = SMTSensorAugment(
        enabled=True,
        noise_p=0.0,
        noise_std=0.0,
        scale_p=1.0,
        scale_min=0.95,
        scale_max=1.05,
    )
    scaled = scale_only_aug(monotonic_sensor)
    assert scaled.shape == (5, 5)
    # Every row must remain strictly increasing along time axis T
    assert np.all(np.diff(scaled, axis=1) > 0), "시간축 순서가 훼손됨 (Time Shuffle 금지)"
    # Ratios must stay within [0.95, 1.05]
    ratios = scaled / monotonic_sensor
    assert ratios.min() >= 0.95 - 1e-6 and ratios.max() <= 1.05 + 1e-6

    # 5) Sensor augmentation with noise + scaling produces stochastic finite output when enabled
    s_aug_on = build_sensor_transform(is_train=True, use_aug=True)
    s_aug_off = build_sensor_transform(is_train=False, use_aug=True)
    np.testing.assert_array_equal(s_aug_off(monotonic_sensor), monotonic_sensor)
    perturbed_samples = [s_aug_on(monotonic_sensor) for _ in range(10)]
    assert any(not np.allclose(p, monotonic_sensor) for p in perturbed_samples)
    assert all(np.isfinite(p).all() and p.shape == (5, 5) for p in perturbed_samples)


# =====================================================================
# 6. CLI Flag & Dry-Run Forward/Backward Smoke Test (GEMINI.md Section 4)
# =====================================================================
def test_cli_flags_and_dry_run_forward_backward(tmp_path: Path) -> None:
    parser = argparse.ArgumentParser()
    add_task_args(parser)
    add_augmentation_args(parser)
    parsed = parser.parse_args(["--task", "multiclass", "--use_aug"])
    assert parsed.task == "multiclass"
    assert parsed.use_aug is True

    seed_everything(42)
    data_dir = build_synthetic_smt_dataset(tmp_path / "smt_data", n_train_pool=24, n_test=6, seq_len=5)
    bundle = load_and_split_metadata(
        data_dir=data_dir,
        seed=42,
        val_ratio=0.25,
        sensor_seq_len=5,
        max_workers=2,
        show_progress=False,
    )
    train_loader, _, _ = create_dataloaders(
        train_records=bundle.train_records,
        val_records=bundle.val_records,
        test_records=bundle.test_records,
        sensor_mean=bundle.sensor_mean,
        sensor_std=bundle.sensor_std,
        task="binary",
        batch_size=4,
        image_size=224,
        use_aug=True,
        num_workers=0,
    )

    # Tiny dummy multimodal model checking (B, 3, 224, 224) + (B, 5, T) -> Loss -> Backward
    class _DummyMultimodalNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vis = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(3, 8))
            self.sen = nn.Sequential(nn.Conv1d(5, 8, kernel_size=3, padding=1), nn.AdaptiveAvgPool1d(1), nn.Flatten())
            self.head = nn.Linear(16, 2)

        def forward(self, x_img: torch.Tensor, x_sen: torch.Tensor) -> torch.Tensor:
            return self.head(torch.cat([self.vis(x_img), self.sen(x_sen)], dim=1))

    model = _DummyMultimodalNet()
    criterion = nn.CrossEntropyLoss()
    imgs, sensors, labels = next(iter(train_loader))

    logits = model(imgs, sensors)
    assert logits.shape == (imgs.shape[0], 2)
    loss = criterion(logits, labels)
    assert torch.isfinite(loss)
    loss.backward()
    for param in model.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Run SMT data pipeline dry-run tests.")
    cli.add_argument("--dry_run", action="store_true", help="Run full offline pytest suite without 6GB dataset")
    cli.parse_args()
    raise SystemExit(pytest.main([__file__, "-v"]))
