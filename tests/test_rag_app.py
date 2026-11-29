"""Offline Dry-Run Verification Suite for Phase 4 (RAG Knowledge Base, SOP Engine & Streamlit Helpers).

Verifies completely offline (no paid API keys, no network access, no GPU required):
1. ``knowledge_base/`` ingestion & local indexing (``src/rag/ingest.py``):
   - Section-level chunking, ``source_file`` / ``section_title`` / ``chunk_id`` metadata integrity,
     JSON persistence (``rag_index.json``), and extensible auto-sync when new ``.txt``/``.md``
     manuals are dropped into the folder.
2. Defect & sensor retrieval accuracy (``src/rag/retriever.py``):
   - Top-1 exact section retrieval across all major SMT defect types (미납/납부족, 과납,
     쇼트/브릿지, 부품 위치 이탈/틀어짐, 냉납, 역삽/오삽), all 5 sensors (``temperature``,
     ``humidity``, ``vibration``, ``acceleration``, ``noise``), and ``g_v``/``g_s`` gate guide.
   - Optional dense embedding extension hook verification.
3. Citation-grounded 4-section SOP report generation (``src/rag/sop_generator.py``):
   - Strict ``[출처: 파일명 §섹션명]`` citations matching actually retrieved chunks.
   - Presence of all 4 structured sections (① 진단 요약 및 모달 신뢰도, ② 시각 Grad-CAM 및 센서 ±σ,
     ③ 매뉴얼 기반 권장 공정 조치 SOP, ④ 참조 근거 원문) and deterministic offline template execution.
4. Anti-hallucination blocking for out-of-manual / unknown queries:
   - Verifies that unknown defect labels and out-of-domain queries fall below ``min_similarity``,
     return zero SOP chunks, and explicitly emit ``"매뉴얼 내 일치하는 조치 기준 없음"``.
5. ``app/streamlit_app.py`` core helper integration:
   - Synthetic demo scenarios (PCB rendering, Grad-CAM overlay, 5-sensor ``±σ`` deviations),
     AI-Hub JSON upload parser, End-to-End ``run_diagnosis_and_rag()``, and automatic discovery
     & CSV loading of ``robustness_summary.csv``, ``fn_analysis.csv``, ``benchmark_latency.csv``,
     and ``confusion_matrix.png``.

Usage:
    pytest tests/test_rag_app.py -v -s
    python3 -m tests.test_rag_app --dry_run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, List, Tuple

from PIL import Image

from app import streamlit_app as app_mod
from src.rag import ingest as ingest_mod
from src.rag import retriever as retriever_mod
from src.rag import sop_generator as sop_mod

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KB_DIR = REPO_ROOT / "knowledge_base"


# =====================================================================
# 1. Knowledge Base Ingestion & Extensibility Tests
# =====================================================================
def test_knowledge_base_ingestion_and_extensibility(tmp_path: Path) -> None:
    index_path = tmp_path / "outputs" / "rag_index.json"
    payload = ingest_mod.ingest_knowledge_base(
        kb_dir=DEFAULT_KB_DIR,
        index_path=index_path,
    )

    assert index_path.exists() and index_path.stat().st_size > 0
    assert payload["num_documents"] >= 2
    assert payload["num_chunks"] >= 12
    assert "smt_defect_sop_manual.md" in payload["indexed_files"]
    assert "smt_sensor_threshold_guide.md" in payload["indexed_files"]

    # Validate strict provenance metadata on every chunk
    seen_chunk_ids = set()
    for ch in payload["chunks"]:
        assert ch["chunk_id"] and ch["chunk_id"] not in seen_chunk_ids
        seen_chunk_ids.add(ch["chunk_id"])
        assert ch["source_file"] in payload["indexed_files"]
        assert ch["section_title"].strip() != ""
        assert ch["text"].strip() != ""
        assert ch["tfidf_norm"] > 0.0

    # Reload persisted JSON index and verify parity
    reloaded = retriever_mod.SMTRAGRetriever.from_index_file(index_path)
    assert reloaded.get_stats()["num_chunks"] == payload["num_chunks"]

    # Extensibility test: drop a new .txt manual into a copy of knowledge_base and verify auto-sync
    custom_kb = tmp_path / "custom_kb"
    shutil.copytree(DEFAULT_KB_DIR, custom_kb)
    custom_index = tmp_path / "custom_rag_index.json"

    r1 = retriever_mod.SMTRAGRetriever.from_knowledge_base(
        kb_dir=custom_kb,
        index_path=custom_index,
        auto_sync=True,
    )
    base_count = r1.get_stats()["num_chunks"]

    new_manual = custom_kb / "custom_aoi_camera_sop.txt"
    new_manual.write_text(
        "[AOI 카메라 렌즈 오염 및 초점 보정 SOP]\n"
        "1. AOI 광학 렌즈 표면에 플럭스 잔사나 먼지가 확인되면 무진 천과 이소프로필알코올(IPA)로 세정한다.\n"
        "2. 캘리브레이션 타깃 보드를 장착하고 오토포커스(Auto-Focus) 및 링 LED 조도 기준값을 재보정한다.\n",
        encoding="utf-8",
    )

    r2 = retriever_mod.SMTRAGRetriever.from_knowledge_base(
        kb_dir=custom_kb,
        index_path=custom_index,
        auto_sync=True,
    )
    assert r2.get_stats()["num_documents"] == r1.get_stats()["num_documents"] + 1
    assert r2.get_stats()["num_chunks"] > base_count

    matches = r2.retrieve("AOI 카메라 렌즈 오염 오토포커스 보정", top_k=2, min_score=0.15)
    assert len(matches) >= 1
    assert matches[0].source_file == "custom_aoi_camera_sop.txt"
    assert "AOI 카메라 렌즈" in matches[0].section_title


# =====================================================================
# 2. Defect, Sensor & Gate Retrieval Accuracy Tests
# =====================================================================
def test_defect_and_sensor_retrieval_accuracy() -> None:
    retriever = retriever_mod.SMTRAGRetriever.from_knowledge_base(
        kb_dir=DEFAULT_KB_DIR,
        index_path=None,
    )

    defect_cases: List[Tuple[str, str, str]] = [
        ("불량_미납 납부족", "smt_defect_sop_manual.md", "미납"),
        ("과납 필렛 과다", "smt_defect_sop_manual.md", "과납"),
        ("불량_납쇼트 브릿지", "smt_defect_sop_manual.md", "쇼트"),
        ("부품 위치 이탈 틀어짐", "smt_defect_sop_manual.md", "위치 이탈"),
        ("불량_냉납 미용융", "smt_defect_sop_manual.md", "냉납"),
        ("역삽 오삽 극성 반전", "smt_defect_sop_manual.md", "역삽"),
    ]
    for query, expected_file, expected_section_kw in defect_cases:
        results = retriever.retrieve(query=query, top_k=3, min_score=0.15)
        assert len(results) >= 1, f"검색 결과 없음: {query}"
        assert results[0].source_file == expected_file, (
            f"잘못된 출처 파일: query={query}, got={results[0].source_file}"
        )
        assert expected_section_kw in results[0].section_title, (
            f"Top-1 섹션 불일치: query={query}, expected_kw={expected_section_kw}, "
            f"got={results[0].section_title}"
        )

    sensor_cases: List[Tuple[str, str]] = [
        ("temperature -2.8σ 저온 이탈", "temperature"),
        ("humidity +2.8σ 고습 이탈", "humidity"),
        ("vibration +3.1σ 고진동 이탈", "vibration"),
        ("acceleration +2.5σ 고가속도 이탈", "acceleration"),
        ("noise +2.6σ 고소음 이탈", "noise"),
        ("g_v g_s 모달 게이트 가중치 해석", "게이트"),
    ]
    for query, expected_section_kw in sensor_cases:
        results = retriever.retrieve(query=query, top_k=2, min_score=0.15)
        assert len(results) >= 1, f"센서/게이트 검색 결과 없음: {query}"
        assert results[0].source_file == "smt_sensor_threshold_guide.md"
        assert expected_section_kw in results[0].section_title, (
            f"센서/게이트 Top-1 불일치: query={query}, got={results[0].section_title}"
        )

    # Verify optional dense embedding extension hook works seamlessly
    def _dummy_embed(texts: List[str]) -> List[List[float]]:
        vecs: List[List[float]] = []
        for t in texts:
            vecs.append([float("냉납" in t) + 0.1, float("쇼트" in t) + 0.1, float("진동" in t) + 0.1])
        return vecs

    dense_retriever = retriever_mod.SMTRAGRetriever.from_knowledge_base(
        kb_dir=DEFAULT_KB_DIR,
        index_path=None,
        embedding_fn=_dummy_embed,
    )
    assert dense_retriever.get_stats()["has_embeddings"] is True
    dense_res = dense_retriever.retrieve("냉납 리플로우", top_k=1, min_score=0.15)
    assert len(dense_res) == 1
    assert dense_res[0].dense_cosine is not None
    assert "냉납" in dense_res[0].section_title


# =====================================================================
# 3. Citation-Grounded 4-Section SOP Report Generation Tests
# =====================================================================
def test_sop_report_citations_and_structure(tmp_path: Path) -> None:
    # Ensure deterministic offline mode regardless of environment variables
    saved_gemini = os.environ.pop("GEMINI_API_KEY", None)
    saved_openai = os.environ.pop("OPENAI_API_KEY", None)
    try:
        retriever = retriever_mod.SMTRAGRetriever.from_knowledge_base(
            kb_dir=DEFAULT_KB_DIR,
            index_path=None,
        )
        demo = app_mod.build_synthetic_demo_sample("solder_short_high_humidity")
        report_dir = tmp_path / "sop_reports"
        report = sop_mod.generate_sop_report(
            xai_summary=demo["xai_summary"],
            retriever=retriever,
            top_k=3,
            min_similarity=0.15,
            use_llm=True,  # Must cleanly fall back to deterministic template when API keys are unset
            output_dir=report_dir,
        )

        assert report["generation_mode"] == "deterministic_template"
        assert report["has_matching_sop"] is True
        assert report["no_match_notice"] is None
        assert report["best_similarity"] >= 0.15

        md = report["markdown"]
        # All 4 mandatory sections must exist in the rendered Markdown
        for heading in (
            "## ① 진단 요약 및 모달 신뢰도 (g_v / g_s) 해석",
            "## ② 시각 Grad-CAM 및 센서 ±σ 이상 징후",
            "## ③ 매뉴얼 기반 권장 공정 조치 SOP",
            "## ④ 참조 근거 원문",
        ):
            assert heading in md, f"필수 섹션 누락: {heading}"

        # Verify every citation in Section ③ matches an actually retrieved chunk (zero fabricated citations)
        retrieved_citations = {c["citation"] for c in report["retrieved_chunks"]}
        assert len(retrieved_citations) >= 2  # Defect SOP + Humidity sensor guide (+ Gate guide)
        assert any("smt_defect_sop_manual.md" in c and "쇼트" in c for c in retrieved_citations)
        assert any("smt_sensor_threshold_guide.md" in c and "humidity" in c for c in retrieved_citations)

        sec3 = report["sections"]["section_3_sop_actions"]
        found_cites = re.findall(r"\[출처:\s*[^\]]+\]", sec3)
        assert len(found_cites) >= 2, "Section ③에 출처 인용 태그가 포함되어야 합니다."
        for cite in found_cites:
            assert cite in retrieved_citations, f"검색되지 않은 출처 인용 탐지(환각 의심): {cite}"
        # High-humidity (+2.8σ) must extract high-humidity SOP and exclude opposite low-humidity steps
        assert "제습기" in sec3 and "가습 설비" not in sec3

        # Saved Markdown & JSON artifacts
        md_path = Path(report["artifacts"]["markdown_path"])
        json_path = Path(report["artifacts"]["json_path"])
        assert md_path.exists() and md_path.stat().st_size > 0
        assert json_path.exists() and json_path.stat().st_size > 0
        loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
        assert loaded_json["sample_id"] == demo["xai_summary"]["sample_id"]
    finally:
        if saved_gemini is not None:
            os.environ["GEMINI_API_KEY"] = saved_gemini
        if saved_openai is not None:
            os.environ["OPENAI_API_KEY"] = saved_openai


# =====================================================================
# 4. Anti-Hallucination Blocking for Unknown / Out-of-Manual Queries
# =====================================================================
def test_unknown_query_blocks_hallucination() -> None:
    retriever = retriever_mod.SMTRAGRetriever.from_knowledge_base(
        kb_dir=DEFAULT_KB_DIR,
        index_path=None,
    )

    # Case A: Free-text out-of-domain queries
    ood_queries = [
        "오늘 저녁 김치찌개 레시피와 양파 볶는 방법",
        "양자 컴퓨팅 초전도 큐비트 위상 게이트 보정",
        "우주 발사체 액체 산소 터보펌프 압력 제어",
    ]
    for q in ood_queries:
        res = sop_mod.generate_sop_from_query(
            query=q,
            retriever=retriever,
            top_k=3,
            min_similarity=0.15,
            use_llm=False,
        )
        assert res["has_matching_sop"] is False, f"미지 질의가 매칭됨: {q} (score={res['best_similarity']})"
        assert res["no_match_notice"] == sop_mod.NO_MATCH_MESSAGE
        assert sop_mod.NO_MATCH_MESSAGE in res["markdown"]
        assert len(res["retrieved_chunks"]) == 0
        assert len(res["citations"]) == 0

    # Case B: XAI JSON with an unseen/unknown defect label and normal sensors
    normal_demo = app_mod.build_synthetic_demo_sample("normal_baseline")
    unknown_xai = json.loads(json.dumps(normal_demo["xai_summary"]))
    unknown_xai["sample_id"] = "unknown_defect_ood_001"
    unknown_xai["prediction"]["pred_class"] = 99
    unknown_xai["prediction"]["pred_label"] = "미지_우주방사선_결정격자붕괴"

    report = sop_mod.generate_sop_report(
        xai_summary=unknown_xai,
        retriever=retriever,
        top_k=3,
        min_similarity=0.15,
        use_llm=False,
    )
    assert report["has_matching_sop"] is False
    assert report["no_match_notice"] == sop_mod.NO_MATCH_MESSAGE
    assert sop_mod.NO_MATCH_MESSAGE in report["sections"]["section_3_sop_actions"]
    assert len(report["sop_actions"]) == 0
    assert len(report["retrieved_chunks"]) == 0

    # Case C: Normal category containing substring '불량' (category_id=6 '정상_납형성불량') must route as normal
    assert sop_mod._is_normal_label("정상_납형성불량") is True
    assert sop_mod._is_normal_label("불량_납형성불량") is False
    assert sop_mod._is_normal_label("Normal (0)") is True
    assert sop_mod._is_normal_label("Defect (1)") is False
    solder_normal_xai = json.loads(json.dumps(normal_demo["xai_summary"]))
    solder_normal_xai["prediction"]["pred_label"] = "정상_납형성불량"
    q_info = sop_mod._build_queries_from_xai(solder_normal_xai)
    assert q_info["primary_kind"] == "normal"


# =====================================================================
# 5. Streamlit Dashboard Helper Integration & CLI Dry-Run Tests
# =====================================================================
def test_streamlit_helpers_and_artifact_viewer(tmp_path: Path) -> None:
    # 5-1. All synthetic demo scenarios build valid RGB images, overlays & XAI summaries
    for scenario_key in app_mod.DEMO_SCENARIOS:
        demo = app_mod.build_synthetic_demo_sample(scenario=scenario_key, image_size=128)
        assert isinstance(demo["original_image"], Image.Image)
        assert isinstance(demo["overlay_image"], Image.Image)
        assert demo["original_image"].size == (128, 128)
        assert demo["overlay_image"].size == (128, 128)
        xai = demo["xai_summary"]
        assert 0.0 <= xai["visual_xai"]["activation_area_ratio"] <= 1.0
        assert len(xai["sensor_xai"]["sensors"]) == 5

    # 5-2. AI-Hub JSON upload parser + lightweight ±σ computation
    aihub_json = {
        "images": [{"file_name": "PR_DEF_001.jpg"}],
        "sensor_data": [
            {
                "sensor_sequence": [
                    {"temperature": 24.5, "humidity": 52.0, "vibration": 0.30, "acceleration": 0.020, "noise": 68.0},
                    {"temperature": 24.6, "humidity": 52.1, "vibration": 0.31, "acceleration": 0.021, "noise": 68.2},
                    {"temperature": 24.5, "humidity": 52.0, "vibration": 0.37, "acceleration": 0.020, "noise": 68.1},
                    {"temperature": 24.4, "humidity": 51.9, "vibration": 0.34, "acceleration": 0.020, "noise": 68.0},
                    {"temperature": 24.5, "humidity": 52.0, "vibration": 0.31, "acceleration": 0.020, "noise": 68.0},
                ]
            }
        ],
    }
    parsed = app_mod.parse_uploaded_sensor_json(json.dumps(aihub_json).encode("utf-8"))
    assert len(parsed) == 5 and all(len(ch) == 5 for ch in parsed)
    dev = app_mod.compute_sensor_deviations_lightweight(
        sensor_values=parsed,
        scaler_stats=app_mod.DEFAULT_TRAIN_SCALER_STATS,
        anomaly_sigma_threshold=2.0,
    )
    assert dev["most_deviated_sensor"] == "vibration"
    assert "vibration" in dev["anomalous_sensors"]
    assert dev["sensors"]["vibration"]["z_peak_signed"] >= 3.0

    # 5-3. End-to-End diagnosis -> RAG SOP helper integration
    vib_demo = app_mod.build_synthetic_demo_sample("misalignment_high_vibration", image_size=128)
    rag_out = app_mod.run_diagnosis_and_rag(
        xai_summary=vib_demo["xai_summary"],
        kb_dir=DEFAULT_KB_DIR,
        index_path=tmp_path / "rag_index.json",
        top_k=3,
        min_similarity=0.15,
        use_llm=False,
        report_output_dir=tmp_path / "dash_reports",
    )
    assert rag_out["sop_report"]["has_matching_sop"] is True
    assert any("위치 이탈" in c for c in rag_out["sop_report"]["citations"])
    assert any("vibration" in c for c in rag_out["sop_report"]["citations"])
    assert (tmp_path / "rag_index.json").exists()

    # 5-4. Experiment & Benchmark Artifact Discovery + CSV Loader (Tab 3)
    out_dir = tmp_path / "outputs_mock"
    exp_dir = out_dir / "exp_gated"
    exp_dir.mkdir(parents=True, exist_ok=True)

    (exp_dir / "robustness_summary.csv").write_text(
        "condition,degradation,severity,f1,g_v_mean,g_s_mean\n"
        "clean,clean,0,0.9930,0.68,0.52\n"
        "gaussian_blur_s2,gaussian_blur,2,0.9610,0.42,0.74\n",
        encoding="utf-8",
    )
    (exp_dir / "fn_analysis.csv").write_text(
        "sample_id,condition,true_defect_label,pred_prob_defect,g_v,g_s\n"
        "sample_101,clean,불량_미납,0.41,0.55,0.49\n",
        encoding="utf-8",
    )
    (exp_dir / "benchmark_latency.csv").write_text(
        "variant,runtime,precision,latency_mean_ms,model_size_mb,test_f1\n"
        "pytorch_fp32_cpu,pytorch,fp32,8.92,92.4,0.9930\n"
        "onnx_int8_cpu,onnxruntime,int8,3.41,23.8,0.9918\n",
        encoding="utf-8",
    )
    Image.new("RGB", (64, 64), (240, 240, 240)).save(exp_dir / "confusion_matrix.png")

    discovered = app_mod.discover_experiment_artifacts(out_dir)
    assert len(discovered["robustness_summary"]) == 1
    assert len(discovered["fn_analysis"]) == 1
    assert len(discovered["benchmark_latency"]) == 1
    assert len(discovered["confusion_matrix"]) == 1

    cols, rob_rows = app_mod.load_csv_records(discovered["robustness_summary"][0])
    assert "condition" in cols and "f1" in cols
    assert len(rob_rows) == 2
    assert abs(float(rob_rows[0]["f1"]) - 0.9930) < 1e-6

    _, lat_rows = app_mod.load_csv_records(discovered["benchmark_latency"][0])
    assert len(lat_rows) == 2
    assert lat_rows[1]["variant"] == "onnx_int8_cpu"

    # 5-5. Standalone CLI --dry_run checks for ingest, retriever, and sop_generator
    ingest_res = ingest_mod.main(["--dry_run", "--kb_dir", str(DEFAULT_KB_DIR)])
    assert ingest_res["num_chunks"] >= 12

    ret_res = retriever_mod.main(
        ["--dry_run", "--kb_dir", str(DEFAULT_KB_DIR), "--query", "냉납 리플로우 피크 온도"]
    )
    assert ret_res["has_match"] is True

    sop_res = sop_mod.main(
        [
            "--dry_run",
            "--kb_dir",
            str(DEFAULT_KB_DIR),
            "--output_dir",
            str(tmp_path / "cli_sop_out"),
        ]
    )
    assert sop_res["has_matching_sop"] is True
    assert Path(sop_res["artifacts"]["markdown_path"]).exists()


# =====================================================================
# Standalone Runner (Supports both pytest and zero-dep --dry_run CLI)
# =====================================================================
def _run_without_pytest() -> int:
    tests: List[Tuple[str, Callable[..., None], bool]] = [
        ("test_knowledge_base_ingestion_and_extensibility", test_knowledge_base_ingestion_and_extensibility, True),
        ("test_defect_and_sensor_retrieval_accuracy", test_defect_and_sensor_retrieval_accuracy, False),
        ("test_sop_report_citations_and_structure", test_sop_report_citations_and_structure, True),
        ("test_unknown_query_blocks_hallucination", test_unknown_query_blocks_hallucination, False),
        ("test_streamlit_helpers_and_artifact_viewer", test_streamlit_helpers_and_artifact_viewer, True),
    ]
    passed = 0
    for name, fn, needs_tmp in tests:
        try:
            if needs_tmp:
                with tempfile.TemporaryDirectory(prefix=f"smt_rag_test_{name}_") as td:
                    fn(Path(td))
            else:
                fn()
            print(f"PASS  {name}")
            passed += 1
        except Exception as exc:
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
            raise
    print(f"\nAll {passed}/{len(tests)} Phase 4 RAG & Dashboard dry-run tests passed.")
    return 0


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description="Run Phase 4 (RAG Knowledge Base, SOP Engine & Streamlit Helpers) dry-run tests."
    )
    cli.add_argument(
        "--dry_run",
        action="store_true",
        help="Execute offline dry-run verification suite without external APIs or GPU",
    )
    cli.parse_args()
    try:
        import pytest  # type: ignore[import-not-found]

        raise SystemExit(pytest.main([__file__, "-v", "-s"]))
    except ImportError:
        raise SystemExit(_run_without_pytest())
