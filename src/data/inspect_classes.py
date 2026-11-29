"""Full-Dataset Class Distribution & Multi-BBox Diagnostic Script.

Scans all JSON files under ``--data_dir`` using multithreaded single-pass parsing to aggregate:
- Actual ``category_id`` and ``category_name`` distribution across Normal (정상) and Defect (불량)
- Number of normal vs defect classes actually observed in the dataset
- Per-class BBox counts, unique sample counts, and representative-label sample counts
- Multi-BBox occurrence counts and ratios (total multi-BBox, multi-category, mixed normal+defect)

Outputs:
- ``outputs/class_distribution.csv`` (configurable via ``--output_csv`` / ``--output_dir``)
- ``configs/class_map.json`` (configurable via ``--class_map_path``)
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from tqdm.auto import tqdm

from src.data.dataset import (
    MULTI_BBOX_RULE_DESCRIPTION,
    resolve_representative_category_id,
)
from src.data.indexing import (
    detect_phase,
    is_defect_category,
    load_yaml_config,
    normalize_sample_id,
)


def _compute_area(ann: Dict[str, Any]) -> float:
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


def _inspect_single_json(json_path: str) -> Optional[Dict[str, Any]]:
    """Parse category metadata and annotations from a single JSON file."""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None

    stem = Path(json_path).stem
    images_meta = data.get("images", [])
    if isinstance(images_meta, list) and len(images_meta) > 0:
        fname = images_meta[0].get("file_name", "")
        if fname:
            stem = Path(fname).stem
    canonical_id = normalize_sample_id(stem)

    cat_map: Dict[int, str] = {
        int(c["id"]): str(c["name"])
        for c in data.get("categories", [])
        if isinstance(c, dict) and "id" in c and "name" in c
    }

    parsed_anns: List[Dict[str, Any]] = []
    for ann in data.get("annotations", []):
        if not isinstance(ann, dict) or ann.get("category_id") is None:
            continue
        cid = int(ann["category_id"])
        cname = cat_map.get(cid, "")
        parsed_anns.append(
            {
                "category_id": cid,
                "category_name": cname,
                "area": _compute_area(ann),
                "is_defect": is_defect_category(cid, cname),
            }
        )

    return {
        "id": canonical_id,
        "phase": detect_phase(json_path),
        "categories": cat_map,
        "annotations": parsed_anns,
    }


def inspect_class_distribution(
    data_dir: str | Path,
    output_csv: str | Path = "outputs/class_distribution.csv",
    class_map_path: str | Path = "configs/class_map.json",
    max_workers: int = 8,
    show_progress: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Inspect all JSON files under ``data_dir`` and export distribution CSV and ``class_map.json``."""
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"데이터 경로가 존재하지 않습니다: {data_path}")

    json_paths: List[str] = []
    for root, _, files in os.walk(data_path):
        for fname in files:
            if os.path.splitext(fname)[1].lower() == ".json":
                json_paths.append(os.path.join(root, fname))
    json_paths.sort()

    if len(json_paths) == 0:
        raise RuntimeError(f"JSON 파일을 찾을 수 없습니다: {data_path}")

    raw_items: List[Dict[str, Any]] = []
    corrupted_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        iterator = executor.map(_inspect_single_json, json_paths)
        if show_progress:
            iterator = tqdm(iterator, total=len(json_paths), desc="클래스 전수 집계")
        for res in iterator:
            if res is None:
                corrupted_count += 1
            else:
                raw_items.append(res)

    # Deduplicate by canonical sample ID to mirror indexing.py and avoid duplicate-folder inflation
    seen_ids = set()
    items: List[Dict[str, Any]] = []
    for item in raw_items:
        if item["id"] not in seen_ids:
            seen_ids.add(item["id"])
            items.append(item)
    duplicate_count = len(raw_items) - len(items)

    # Global category name dictionary gathered from observed JSON metadata
    known_cat_names: Dict[int, str] = {}
    bbox_counts: Dict[int, int] = defaultdict(int)
    sample_counts: Dict[int, int] = defaultdict(int)
    rep_sample_counts: Dict[int, int] = defaultdict(int)
    multi_bbox_class_samples: Dict[int, int] = defaultdict(int)
    train_pool_sample_counts: Dict[int, int] = defaultdict(int)
    test_sample_counts: Dict[int, int] = defaultdict(int)

    total_samples = len(items)
    multi_bbox_samples = 0
    multi_category_samples = 0
    mixed_normal_defect_samples = 0
    no_annotation_samples = 0

    for item in items:
        for cid, cname in item["categories"].items():
            if cid not in known_cat_names and cname:
                known_cat_names[cid] = cname

        anns = item["annotations"]
        if len(anns) == 0:
            no_annotation_samples += 1
            continue

        is_multi_bbox = len(anns) > 1
        if is_multi_bbox:
            multi_bbox_samples += 1

        unique_cids = set()
        has_normal = False
        has_defect = False

        for ann in anns:
            cid = ann["category_id"]
            cname = ann["category_name"]
            if cname and cid not in known_cat_names:
                known_cat_names[cid] = cname
            bbox_counts[cid] += 1
            unique_cids.add(cid)
            if ann["is_defect"]:
                has_defect = True
            else:
                has_normal = True

        if len(unique_cids) > 1:
            multi_category_samples += 1
        if has_normal and has_defect:
            mixed_normal_defect_samples += 1

        phase = item["phase"]
        for cid in unique_cids:
            sample_counts[cid] += 1
            if is_multi_bbox:
                multi_bbox_class_samples[cid] += 1
            if phase == "Training":
                train_pool_sample_counts[cid] += 1
            elif phase == "Validation":
                test_sample_counts[cid] += 1

        rep_cid = resolve_representative_category_id(anns)
        if rep_cid is not None:
            rep_sample_counts[rep_cid] += 1

    observed_cat_ids = sorted(sample_counts.keys())
    if len(observed_cat_ids) == 0:
        raise RuntimeError("유효한 category_id가 포함된 annotation을 하나도 찾지 못했습니다.")

    rows: List[Dict[str, Any]] = []
    normal_cat_ids: List[int] = []
    defect_cat_ids: List[int] = []

    for cid in observed_cat_ids:
        cname = known_cat_names.get(cid, f"category_{cid}")
        defect_flag = is_defect_category(cid, cname)
        status = "defect" if defect_flag else "normal"
        if defect_flag:
            defect_cat_ids.append(cid)
        else:
            normal_cat_ids.append(cid)

        s_cnt = sample_counts[cid]
        mb_cnt = multi_bbox_class_samples[cid]
        rows.append(
            {
                "category_id": cid,
                "category_name": cname,
                "status": status,
                "bbox_count": bbox_counts[cid],
                "sample_count": s_cnt,
                "sample_ratio_pct": round((s_cnt / total_samples) * 100.0, 4) if total_samples else 0.0,
                "rep_sample_count": rep_sample_counts[cid],
                "multi_bbox_sample_count": mb_cnt,
                "multi_bbox_ratio_pct": round((mb_cnt / s_cnt) * 100.0, 4) if s_cnt else 0.0,
                "train_pool_sample_count": train_pool_sample_counts[cid],
                "test_sample_count": test_sample_counts[cid],
            }
        )

    df = pd.DataFrame(rows)

    # Save outputs/class_distribution.csv
    csv_out = Path(output_csv)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_out, index=False, encoding="utf-8-sig")

    # Build contiguous 0-based multiclass index mapping strictly from observed classes
    category_id_to_idx = {str(cid): idx for idx, cid in enumerate(observed_cat_ids)}
    idx_to_category_id = {str(idx): cid for idx, cid in enumerate(observed_cat_ids)}
    idx_to_name = {
        str(idx): known_cat_names.get(cid, f"category_{cid}")
        for idx, cid in enumerate(observed_cat_ids)
    }
    category_id_to_name = {
        str(cid): known_cat_names.get(cid, f"category_{cid}")
        for cid in observed_cat_ids
    }

    summary = {
        "total_json_files": len(json_paths),
        "total_unique_samples": total_samples,
        "duplicate_samples_skipped": duplicate_count,
        "corrupted_json_skipped": corrupted_count,
        "no_annotation_samples": no_annotation_samples,
        "multi_bbox_samples": multi_bbox_samples,
        "multi_bbox_ratio_pct": round((multi_bbox_samples / total_samples) * 100.0, 4)
        if total_samples
        else 0.0,
        "multi_category_samples": multi_category_samples,
        "multi_category_ratio_pct": round((multi_category_samples / total_samples) * 100.0, 4)
        if total_samples
        else 0.0,
        "mixed_normal_defect_samples": mixed_normal_defect_samples,
        "mixed_normal_defect_ratio_pct": round(
            (mixed_normal_defect_samples / total_samples) * 100.0, 4
        )
        if total_samples
        else 0.0,
    }

    class_map: Dict[str, Any] = {
        "schema_version": "1.0",
        "num_classes": len(observed_cat_ids),
        "num_normal_classes": len(normal_cat_ids),
        "num_defect_classes": len(defect_cat_ids),
        "normal_category_ids": normal_cat_ids,
        "defect_category_ids": defect_cat_ids,
        "multi_bbox_rule": MULTI_BBOX_RULE_DESCRIPTION,
        "summary": summary,
        "category_id_to_idx": category_id_to_idx,
        "idx_to_category_id": idx_to_category_id,
        "idx_to_name": idx_to_name,
        "category_id_to_name": category_id_to_name,
    }

    # Save configs/class_map.json
    map_out = Path(class_map_path)
    map_out.parent.mkdir(parents=True, exist_ok=True)
    with open(map_out, "w", encoding="utf-8") as f:
        json.dump(class_map, f, indent=2, ensure_ascii=False)

    return df, class_map


def _print_report(df: pd.DataFrame, class_map: Dict[str, Any], csv_path: str | Path, map_path: str | Path) -> None:
    s = class_map["summary"]
    print("\n[SMT 데이터셋 클래스 분포 및 다중 BBox 전수 집계 결과]")
    print(f"  - 고유 샘플 수               : {s['total_unique_samples']:,}개 (중복 제외: {s['duplicate_samples_skipped']:,}건)")
    print(
        f"  - 관측 클래스 수             : 총 {class_map['num_classes']}개 "
        f"(정상: {class_map['num_normal_classes']}개 / 불량: {class_map['num_defect_classes']}개)"
    )
    print(f"  - 다중 BBox 샘플 수/비율     : {s['multi_bbox_samples']:,}개 ({s['multi_bbox_ratio_pct']:.2f}%)")
    print(f"  - 다중 클래스 혼재 샘플      : {s['multi_category_samples']:,}개 ({s['multi_category_ratio_pct']:.2f}%)")
    print(f"  - 정상+불량 혼재 샘플        : {s['mixed_normal_defect_samples']:,}개 ({s['mixed_normal_defect_ratio_pct']:.2f}%)")
    print(f"  - 어노테이션 누락 샘플       : {s['no_annotation_samples']:,}개")
    print(f"  - CSV 저장 완료              : {csv_path}")
    print(f"  - class_map.json 저장 완료   : {map_path}")
    print("\n[상위 10개 클래스 분포 (sample_count 기준)]")
    print(
        df.sort_values("sample_count", ascending=False)
        .head(10)[["category_id", "category_name", "status", "sample_count", "rep_sample_count", "multi_bbox_ratio_pct"]]
        .to_string(index=False)
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect actual category_id/category_name distribution & multi-BBox stats across all SMT JSON files."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="YAML 설정 파일 경로")
    parser.add_argument("--data_dir", type=str, default=None, help="데이터셋 루트 경로")
    parser.add_argument("--output_dir", type=str, default=None, help="결과 CSV 저장 폴더")
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="분포 CSV 저장 경로 (미지정 시 <output_dir>/class_distribution.csv)",
    )
    parser.add_argument(
        "--class_map_path",
        type=str,
        default=None,
        help="class_map.json 저장 경로 (기본: configs/class_map.json)",
    )
    parser.add_argument("--parse_workers", type=int, default=None, help="JSON 파싱 스레드 수")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = load_yaml_config(args.config) if os.path.exists(args.config) else {}

    data_dir = args.data_dir or cfg.get("paths", {}).get("data_dir", "data/smt_data")
    output_dir = args.output_dir or cfg.get("paths", {}).get("output_dir", "outputs")
    output_csv = args.output_csv or str(Path(output_dir) / "class_distribution.csv")
    class_map_path = args.class_map_path or cfg.get("paths", {}).get("class_map_path", "configs/class_map.json")
    parse_workers = (
        args.parse_workers
        if args.parse_workers is not None
        else cfg.get("data", {}).get("parse_workers", 8)
    )

    df, class_map = inspect_class_distribution(
        data_dir=data_dir,
        output_csv=output_csv,
        class_map_path=class_map_path,
        max_workers=parse_workers,
    )
    _print_report(df, class_map, output_csv, class_map_path)


if __name__ == "__main__":
    main()
