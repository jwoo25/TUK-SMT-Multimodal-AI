"""Citation-Grounded XAI-to-SOP Report Generator for SMT Multimodal Diagnosis.

Consumes the structured XAI evidence JSON emitted by ``src/xai/gradcam.py``
(predicted class & confidence, Grad-CAM activation area ratio & peak coordinates,
5-sensor ``±σ`` deviations, and Gated Fusion ``g_v``/``g_s`` weights), retrieves
relevant SMT process manual chunks via ``src/rag/retriever.py``, and generates a
4-section Markdown & JSON diagnostic SOP report strictly adhering to ``GEMINI.md``:

1. **① 진단 요약 및 모달 신뢰도 (g_v / g_s) 해석**
2. **② 시각 Grad-CAM 및 센서 ±σ 이상 징후**
3. **③ 매뉴얼 기반 권장 공정 조치 SOP**
4. **④ 참조 근거 원문**

Anti-Hallucination Guarantees
-----------------------------
- Every procedural recommendation cites its exact manual origin as
  ``[출처: <source_file> §<section_title>]``.
- When retrieval similarity falls below ``min_similarity`` (default ``0.15``),
  the generator NEVER fabricates procedures and explicitly outputs
  **"매뉴얼 내 일치하는 조치 기준 없음"**.
- Runs 100% deterministically offline by default; optionally calls Gemini or OpenAI
  REST APIs ONLY when ``GEMINI_API_KEY`` or ``OPENAI_API_KEY`` is set AND matching
  evidence chunks were found, falling back to the deterministic template engine on
  any network or API failure.

CLI Usage
---------
Offline dry-run verification::

    python -m src.rag.sop_generator --dry_run --kb_dir knowledge_base --output_dir outputs/rag_dryrun

Generate from a saved XAI summary JSON::

    python -m src.rag.sop_generator \\
        --xai_json outputs/xai/sample_xai_summary.json \\
        --kb_dir knowledge_base \\
        --output_dir outputs/rag_reports
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from src.rag.retriever import (
    DEFAULT_MIN_SIMILARITY,
    RetrievedChunk,
    SMTRAGRetriever,
    format_citation,
)

NO_MATCH_MESSAGE: str = "매뉴얼 내 일치하는 조치 기준 없음"

SENSOR_KO_NAMES: Dict[str, str] = {
    "temperature": "온도 (temperature)",
    "humidity": "습도 (humidity)",
    "vibration": "진동 (vibration)",
    "acceleration": "가속도 (acceleration)",
    "noise": "소음 (noise)",
}

SENSOR_DIRECTION_KEYWORDS: Dict[str, Dict[str, str]] = {
    "temperature": {"high": "고온 이탈", "low": "저온 이탈"},
    "humidity": {"high": "고습 이탈", "low": "저습 이탈"},
    "vibration": {"high": "고진동 이탈", "low": "저진동 신호 저하"},
    "acceleration": {"high": "고가속도 이탈", "low": "저가속도 신호 저하"},
    "noise": {"high": "고소음 이탈", "low": "저소음 이탈"},
}


# =====================================================================
# Pure Helpers: Spatial Localization, Sensor Grading & Gate Analysis
# =====================================================================
def describe_peak_region(peak_xy_norm: Optional[Sequence[float]]) -> str:
    """Translate normalized ``[x, y]`` coordinates in ``[0, 1]`` into a human-readable PCB zone."""
    if not peak_xy_norm or len(peak_xy_norm) < 2:
        return "위치 정보 없음"
    x = float(peak_xy_norm[0])
    y = float(peak_xy_norm[1])

    x_pos = "좌측" if x < 0.33 else ("우측" if x > 0.67 else "중앙")
    y_pos = "상단" if y < 0.33 else ("하단" if y > 0.67 else "중단")
    if x_pos == "중앙" and y_pos == "중단":
        return "정중앙 영역"
    return f"{x_pos} {y_pos} 영역"


def classify_sigma_band(abs_sigma: float) -> str:
    """Classify absolute ``|σ|`` deviation according to ``smt_sensor_threshold_guide.md §1``."""
    v = abs(float(abs_sigma))
    if v >= 3.0:
        return "위험 (Critical, |z|>=3.0σ)"
    if v >= 2.0:
        return "경고 (Warning, 2.0σ<=|z|<3.0σ)"
    if v >= 1.5:
        return "주의 (Watch, 1.5σ<=|z|<2.0σ)"
    return "정상 (Normal, |z|<1.5σ)"


def analyze_gate_weights(gates: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Interpret Gated Fusion ``g_v`` and ``g_s`` scalar weights using manual rules."""
    if not gates or "g_v" not in gates or "g_s" not in gates:
        return {
            "available": False,
            "pattern": "unavailable",
            "pattern_ko": "게이트 정보 없음 (비-Gated 모델)",
            "g_v": None,
            "g_s": None,
            "w_v_pct": None,
            "w_s_pct": None,
            "summary": "해당 예측 결과에는 Gated Fusion 모달 가중치(`g_v`, `g_s`)가 포함되어 있지 않습니다.",
        }

    g_v = float(gates["g_v"])
    g_s = float(gates["g_s"])
    denom = max(g_v + g_s, 1e-8)
    w_v_pct = round(100.0 * g_v / denom, 2)
    w_s_pct = round(100.0 * g_s / denom, 2)
    diff = g_v - g_s

    if g_v < 0.35 and g_s < 0.35:
        pattern = "both_low"
        pattern_ko = "양측 저신뢰 패턴 (g_v < 0.35 및 g_s < 0.35)"
        summary = (
            f"시각 게이트 `g_v={g_v:.4f}` ({w_v_pct:.1f}%)와 센서 게이트 `g_s={g_s:.4f}` ({w_s_pct:.1f}%)가 "
            "모두 0.35 미만으로 낮아 영상·센서 동시 열화 또는 미학습 분포 가능성이 높습니다."
        )
    elif diff >= 0.15:
        pattern = "vision_dominant"
        pattern_ko = "시각 우세 패턴 (g_v > g_s, g_v - g_s >= 0.15)"
        summary = (
            f"시각 게이트 `g_v={g_v:.4f}` ({w_v_pct:.1f}%)가 센서 게이트 `g_s={g_s:.4f}` ({w_s_pct:.1f}%)보다 "
            "뚜렷하게 우세합니다. PCB 외관 결함 특징이 판정을 주도했거나 센서 변동이 경미/저신뢰 상태입니다."
        )
    elif -diff >= 0.15:
        pattern = "sensor_dominant"
        pattern_ko = "센서 우세 패턴 (g_s > g_v, g_s - g_v >= 0.15)"
        summary = (
            f"센서 게이트 `g_s={g_s:.4f}` ({w_s_pct:.1f}%)가 시각 게이트 `g_v={g_v:.4f}` ({w_v_pct:.1f}%)보다 "
            "뚜렷하게 우세합니다. 설비 센서 이상 패턴이 판정에 크게 기여했거나 영상 열화(블러/조명 변화)가 의심됩니다."
        )
    else:
        pattern = "balanced"
        pattern_ko = "균형 기여 패턴 (|g_v - g_s| < 0.15)"
        summary = (
            f"시각 게이트 `g_v={g_v:.4f}` ({w_v_pct:.1f}%)와 센서 게이트 `g_s={g_s:.4f}` ({w_s_pct:.1f}%)가 "
            "균형 있게 결합되어 외관 특징과 설비 센서 신호가 상호 보완적으로 진단에 기여했습니다."
        )

    return {
        "available": True,
        "pattern": pattern,
        "pattern_ko": pattern_ko,
        "g_v": round(g_v, 4),
        "g_s": round(g_s, 4),
        "w_v_pct": w_v_pct,
        "w_s_pct": w_s_pct,
        "summary": summary,
    }


def _is_normal_label(pred_label: str) -> bool:
    cleaned = pred_label.strip()
    low = cleaned.lower()
    if cleaned.startswith("정상") or low.startswith("normal"):
        return True
    if cleaned.startswith("불량") or low.startswith("defect"):
        return False
    return False


def _is_generic_binary_defect(pred_label: str) -> bool:
    low = pred_label.strip().lower()
    return low in {"defect", "defect (1)", "class_1", "불량", "불량 (1)"}


def _build_queries_from_xai(xai_summary: Dict[str, Any]) -> Dict[str, Any]:
    """Build structured, grounded retrieval queries from an XAI summary payload."""
    pred = xai_summary.get("prediction", {})
    pred_label = str(pred.get("pred_label", "")).strip()
    sensor_xai = xai_summary.get("sensor_xai", {})
    sensors_map: Dict[str, Dict[str, Any]] = sensor_xai.get("sensors", {}) or {}
    anomalous_sensors: List[str] = list(sensor_xai.get("anomalous_sensors", []) or [])

    # Also detect sensors >= 2.0σ directly in case anomalous_sensors wasn't pre-populated
    threshold = float(sensor_xai.get("anomaly_sigma_threshold", 2.0))
    if not anomalous_sensors and sensors_map:
        for feat, info in sensors_map.items():
            if bool(info.get("is_anomalous")) or abs(float(info.get("z_peak_signed", 0.0))) >= threshold:
                anomalous_sensors.append(feat)

    # 1. Primary defect / process query
    if _is_normal_label(pred_label):
        primary_query = "설비 센서 ±σ 이탈 구간별 표준 점검 등급 정상 구간 Normal"
        primary_kind = "normal"
    elif _is_generic_binary_defect(pred_label):
        primary_query = "일반 불량 1차 현장 점검 절차 Defect Triage SOP"
        primary_kind = "generic_defect"
    else:
        primary_query = pred_label
        primary_kind = "specific_defect"

    # 2. Per-anomalous-sensor queries (only for actually anomalous sensors!)
    sensor_queries: List[Tuple[str, str]] = []
    for feat in anomalous_sensors:
        info = sensors_map.get(feat, {})
        z_peak = float(info.get("z_peak_signed", 0.0))
        direction = str(info.get("direction", "high" if z_peak >= 0 else "low"))
        dir_kw = SENSOR_DIRECTION_KEYWORDS.get(feat, {}).get(direction, "이탈")
        sensor_queries.append((feat, f"{feat} {z_peak:+.2f}σ {dir_kw} 설비 점검 기준"))

    return {
        "pred_label": pred_label,
        "primary_kind": primary_kind,
        "primary_query": primary_query,
        "sensor_queries": sensor_queries,
        "anomalous_sensors": anomalous_sensors,
    }


# =====================================================================
# Verbatim SOP Step Extraction (Strict Evidence Grounding)
# =====================================================================
def _narrow_chunk_text_by_direction(text: str, direction_hint: Optional[str]) -> str:
    """When a sensor chunk has both ``high`` and ``low`` ### subsections, isolate the matching one."""
    if direction_hint not in ("high", "low"):
        return text

    lines = text.splitlines()
    sub_blocks: List[Tuple[str, List[str]]] = []
    cur_head = ""
    cur_lines: List[str] = []
    for ln in lines:
        if ln.strip().startswith("### "):
            if cur_head or cur_lines:
                sub_blocks.append((cur_head, cur_lines))
            cur_head = ln.strip()
            cur_lines = [ln]
        else:
            cur_lines.append(ln)
    if cur_head or cur_lines:
        sub_blocks.append((cur_head, cur_lines))

    if len(sub_blocks) < 2:
        return text

    target_tag = f"direction: `{direction_hint}`"
    alt_tag = f"direction: {direction_hint}"
    matched_blocks = [
        "\n".join(b_lines)
        for head, b_lines in sub_blocks
        if (target_tag in head.lower() or alt_tag in head.lower())
    ]
    return "\n\n".join(matched_blocks) if matched_blocks else text


def _extract_sop_steps_from_chunk(
    chunk: RetrievedChunk,
    max_steps: int = 5,
    direction_hint: Optional[str] = None,
) -> List[str]:
    """Extract verbatim actionable SOP/inspection bullet or numbered lines from a chunk.

    Never invents or rewrites procedural instructions outside the chunk text.
    """
    scoped_text = _narrow_chunk_text_by_direction(chunk.text, direction_hint=direction_hint)
    lines = [ln.strip() for ln in scoped_text.splitlines()]
    in_sop_block = False
    sop_items: List[str] = []
    fallback_items: List[str] = []

    sop_heading_re = re.compile(r"(조치\s*절차|점검\s*기준|현장\s*활용\s*조치|SOP|대응\s*원칙)", re.IGNORECASE)
    numbered_re = re.compile(r"^(?:\d+\.\s+|[-*]\s+)(.+)$")

    for ln in lines:
        if not ln:
            continue
        if ln.startswith("#"):
            in_sop_block = bool(sop_heading_re.search(ln))
            continue
        if sop_heading_re.search(ln) and (ln.endswith(":") or "**" in ln):
            in_sop_block = True
            continue

        m = numbered_re.match(ln)
        if m:
            item_text = m.group(1).strip()
            if in_sop_block:
                sop_items.append(item_text)
            elif len(item_text) >= 12:
                fallback_items.append(item_text)

    selected = sop_items if sop_items else fallback_items
    if not selected:
        # Use non-heading verbatim sentences from the chunk
        non_headings = [ln for ln in lines if ln and not ln.startswith("#") and not ln.startswith("|")]
        selected = non_headings[:max_steps]

    return selected[:max_steps]


# =====================================================================
# Optional Grounded LLM Summarizer (Only when API key is configured)
# =====================================================================
def _call_optional_llm(
    prompt: str,
    timeout_sec: int = 20,
) -> Tuple[Optional[str], Optional[str]]:
    """Optionally call Gemini or OpenAI REST API using stdlib ``urllib`` when API key is set.

    Returns ``(generated_text, mode_name)`` or ``(None, None)`` if no key is configured or
    if the request fails (offline / timeout / auth error).
    """
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

    system_instruction = (
        "당신은 SMT 공정 품질 엔지니어 보조 AI입니다. "
        "반드시 제공된 매뉴얼 검색 근거 원문에 명시된 내용만 사용하여 요약하십시오. "
        "근거에 없는 수치, 파라미터, 절차를 절대 창작(Hallucination)하지 마십시오. "
        "모든 조치 항목 끝에는 제공된 정확한 인용 태그 `[출처: 파일명 §섹션명]`을 반드시 포함하십시오."
    )

    if gemini_key:
        model_name = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={gemini_key}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 1024},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            candidates = body.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(str(p.get("text", "")) for p in parts).strip()
                if text:
                    return text, "gemini_llm"
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError):
            pass

    if openai_key:
        model_name = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        url = "https://api.openai.com/v1/chat/completions"
        payload = {
            "model": model_name,
            "temperature": 0.0,
            "max_tokens": 1024,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {openai_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choices = body.get("choices", [])
            if choices:
                text = str(choices[0].get("message", {}).get("content", "")).strip()
                if text:
                    return text, "openai_llm"
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError):
            pass

    return None, None


# =====================================================================
# Core Report Builders (XAI-Driven & Free-Text Query)
# =====================================================================
def generate_sop_report(
    xai_summary: Union[Dict[str, Any], str, Path],
    retriever: SMTRAGRetriever,
    top_k: int = 3,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    use_llm: bool = False,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Generate a citation-grounded 4-section SMT XAI-SOP report from XAI evidence JSON.

    Args:
        xai_summary: XAI summary dictionary from ``src.xai.gradcam.extract_sample_xai`` or
            path to the saved ``*_xai_summary.json`` file.
        retriever: Initialized ``SMTRAGRetriever`` over ``knowledge_base/``.
        top_k: Maximum chunks retrieved per query track (default ``3``).
        min_similarity: Minimum similarity score to accept a manual chunk (default ``0.15``).
            Below this cutoff, the generator emits ``NO_MATCH_MESSAGE`` with zero fabrication.
        use_llm: If ``True``, attempts optional Gemini/OpenAI summarization when an API key
            is present AND matching chunks were retrieved. Falls back seamlessly to the
            deterministic template engine when keys are absent or offline.
        output_dir: Optional directory to save ``<sample_id>_sop_report.md`` and
            ``<sample_id>_sop_report.json``.

    Returns:
        Structured report dictionary containing ``markdown``, ``sections``, ``citations``,
        ``retrieved_chunks``, ``has_matching_sop``, and ``generation_mode``.
    """
    if isinstance(xai_summary, (str, Path)):
        with open(xai_summary, "r", encoding="utf-8") as f:
            xai = json.load(f)
    else:
        xai = dict(xai_summary)

    sample_id = str(xai.get("sample_id", "unknown_sample"))
    pred = xai.get("prediction", {})
    pred_label = str(pred.get("pred_label", "unknown"))
    pred_class = pred.get("pred_class", -1)
    confidence = float(pred.get("confidence", 0.0))
    visual_xai = xai.get("visual_xai", {}) or {}
    sensor_xai = xai.get("sensor_xai", {}) or {}
    gates_info = analyze_gate_weights(xai.get("gates"))

    query_plan = _build_queries_from_xai(xai)

    # Track A: Primary defect/status retrieval (strictly checked against min_similarity)
    primary_diag = retriever.retrieve_with_diagnostics(
        query=query_plan["primary_query"],
        top_k=top_k,
        min_score=min_similarity,
    )
    primary_matches: List[RetrievedChunk] = list(primary_diag["matches"])
    best_similarity = float(primary_diag["best_raw_score"])

    # Track B: Sensor threshold retrieval ONLY for actually anomalous sensors
    sensor_matches: List[RetrievedChunk] = []
    chunk_direction_hints: Dict[str, str] = {}
    sensors_map_early: Dict[str, Dict[str, Any]] = sensor_xai.get("sensors", {}) or {}
    seen_chunk_ids = {c.chunk_id for c in primary_matches}
    for feat, s_query in query_plan["sensor_queries"]:
        s_diag = retriever.retrieve_with_diagnostics(
            query=s_query,
            top_k=1,
            min_score=min_similarity,
            source_filter=None,
        )
        best_similarity = max(best_similarity, float(s_diag["best_raw_score"]))
        feat_info = sensors_map_early.get(feat, {})
        feat_dir = str(
            feat_info.get(
                "direction",
                "high" if float(feat_info.get("z_peak_signed", 0.0)) >= 0 else "low",
            )
        )
        for ch in s_diag["matches"]:
            if feat_dir in ("high", "low"):
                chunk_direction_hints[ch.chunk_id] = feat_dir
            if ch.chunk_id not in seen_chunk_ids:
                sensor_matches.append(ch)
                seen_chunk_ids.add(ch.chunk_id)

    # Track C: Optional gate-guide reference for Section ① (does NOT override Track A/B no-match!)
    gate_reference_chunk: Optional[RetrievedChunk] = None
    if gates_info["available"] and (primary_matches or sensor_matches):
        gate_diag = retriever.retrieve_with_diagnostics(
            query="g_v g_s 모달 게이트 가중치 해석 가이드",
            top_k=1,
            min_score=min_similarity,
        )
        if gate_diag["matches"]:
            gate_reference_chunk = gate_diag["matches"][0]

    sop_chunks: List[RetrievedChunk] = primary_matches + sensor_matches
    has_matching_sop = len(sop_chunks) > 0

    all_cited_chunks: List[RetrievedChunk] = list(sop_chunks)
    if gate_reference_chunk is not None and gate_reference_chunk.chunk_id not in seen_chunk_ids:
        all_cited_chunks.append(gate_reference_chunk)
        seen_chunk_ids.add(gate_reference_chunk.chunk_id)

    # -----------------------------------------------------------------
    # Section ①: 진단 요약 및 모달 신뢰도 (g_v / g_s) 해석
    # -----------------------------------------------------------------
    sec1_lines: List[str] = [
        f"- **샘플 ID**: `{sample_id}`",
        f"- **예측 판정**: `{pred_label}` (Class Index: `{pred_class}`, 신뢰도: **{confidence * 100.0:.2f}%**)",
    ]
    if gates_info["available"]:
        gate_cite = f" {gate_reference_chunk.citation}" if gate_reference_chunk is not None else ""
        sec1_lines.append(
            f"- **모달 게이트 가중치**: Visual Gate `g_v = {gates_info['g_v']:.4f}` "
            f"(상대 기여도 {gates_info['w_v_pct']:.1f}%) / "
            f"Sensor Gate `g_s = {gates_info['g_s']:.4f}` "
            f"(상대 기여도 {gates_info['w_s_pct']:.1f}%)"
        )
        sec1_lines.append(f"- **게이트 패턴 판독**: **{gates_info['pattern_ko']}** — {gates_info['summary']}{gate_cite}")
    else:
        sec1_lines.append(f"- **모달 게이트 가중치**: {gates_info['summary']}")
    section_1_md = "\n".join(sec1_lines)

    # -----------------------------------------------------------------
    # Section ②: 시각 Grad-CAM 및 센서 ±σ 이상 징후
    # -----------------------------------------------------------------
    act_pct = float(visual_xai.get("activation_area_percent", float(visual_xai.get("activation_area_ratio", 0.0)) * 100.0))
    act_thr = float(visual_xai.get("activation_threshold", 0.5))
    peak_xy = visual_xai.get("peak_xy_norm")
    peak_zone = describe_peak_region(peak_xy)
    cam_max = float(visual_xai.get("cam_max", 0.0))
    cam_mean = float(visual_xai.get("cam_mean", 0.0))

    sec2_lines: List[str] = [
        "### 시각 근거 (Grad-CAM)",
        f"- **활성화 면적 비율 (임계치 ≥ {act_thr:.2f})**: **{act_pct:.2f}%** (`cam_mean={cam_mean:.4f}`, `cam_max={cam_max:.4f}`)",
        (
            f"- **최대 활성화 피크 좌표**: `x={peak_xy[0]:.4f}, y={peak_xy[1]:.4f}` ({peak_zone})"
            if peak_xy and len(peak_xy) >= 2
            else "- **최대 활성화 피크 좌표**: 정보 없음"
        ),
        "",
        "### 설비 센서 근거 (Train 분포 대비 ±σ 이탈)",
    ]
    sensors_map: Dict[str, Dict[str, Any]] = sensor_xai.get("sensors", {}) or {}
    anomalous_list = query_plan["anomalous_sensors"]
    sigma_thr = float(sensor_xai.get("anomaly_sigma_threshold", 2.0))

    if anomalous_list:
        anom_desc = ", ".join(
            f"`{f}` ({sensors_map.get(f, {}).get('formatted_sigma', 'N/A')})"
            for f in anomalous_list
        )
        sec2_lines.append(f"- **이상 감지 센서 (`|z| >= {sigma_thr:.1f}σ`)**: {anom_desc}")
    else:
        sec2_lines.append(f"- **이상 감지 센서 (`|z| >= {sigma_thr:.1f}σ`)**: 없음 (전 5대 센서 정상 범위)")

    if sensors_map:
        sec2_lines.extend(
            [
                "",
                "| 센서 채널 | 실측 평균 | Train 기준 (μ ± σ) | 최대 이탈 (±σ) | 피크 시점 | 판정 등급 |",
                "| :--- | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for feat in sensor_xai.get("features", list(sensors_map.keys())):
            info = sensors_map.get(feat)
            if not info:
                continue
            ko_name = SENSOR_KO_NAMES.get(feat, feat)
            s_mean = float(info.get("sample_mean", 0.0))
            t_mean = float(info.get("train_mean", 0.0))
            t_std = float(info.get("train_std", 1.0))
            z_peak = float(info.get("z_peak_signed", 0.0))
            z_abs = float(info.get("z_abs_max", abs(z_peak)))
            t_idx = int(info.get("z_peak_timestep", 0))
            grade = classify_sigma_band(z_abs)
            sec2_lines.append(
                f"| {ko_name} | {s_mean:.4f} | {t_mean:.4f} ± {t_std:.4f} | **`{z_peak:+.2f}σ`** | `t={t_idx}` | {grade} |"
            )
    section_2_md = "\n".join(sec2_lines)

    # -----------------------------------------------------------------
    # Section ③: 매뉴얼 기반 권장 공정 조치 SOP (Strict Anti-Hallucination)
    # -----------------------------------------------------------------
    generation_mode = "deterministic_template"
    sop_action_items: List[Dict[str, str]] = []

    if not has_matching_sop:
        section_3_md = (
            f"> **[근거 미일치 경고] {NO_MATCH_MESSAGE}**\n>\n"
            f"> 질의(`{query_plan['primary_query']}`)에 대한 매뉴얼 최고 유사도가 `{best_similarity:.4f}`로 "
            f"임계치(`{min_similarity:.2f}`) 미만입니다. `GEMINI.md` 환각 금지 원칙에 따라 "
            "매뉴얼에 근거하지 않은 임의 공정 조치 절차를 생성하지 않습니다. "
            "`knowledge_base/` 폴더에 해당 결함 또는 설비 매뉴얼을 추가한 뒤 재색인하십시오."
        )
    else:
        sec3_lines: List[str] = []
        for ch in sop_chunks:
            extracted_steps = _extract_sop_steps_from_chunk(
                ch,
                max_steps=5,
                direction_hint=chunk_direction_hints.get(ch.chunk_id),
            )
            sec3_lines.append(f"#### {ch.section_title} {ch.citation}")
            for step in extracted_steps:
                sec3_lines.append(f"- {step} {ch.citation}")
                sop_action_items.append(
                    {
                        "action": step,
                        "citation": ch.citation,
                        "source_file": ch.source_file,
                        "section_title": ch.section_title,
                        "chunk_id": ch.chunk_id,
                    }
                )
            sec3_lines.append("")
        deterministic_sec3 = "\n".join(sec3_lines).strip()

        if use_llm:
            evidence_bundle = "\n\n".join(
                f"=== {c.citation} (유사도 {c.score:.4f}) ===\n{c.text}" for c in sop_chunks
            )
            llm_prompt = (
                f"진단 요약:\n{section_1_md}\n\n"
                f"XAI 및 센서 이상 징후:\n{section_2_md}\n\n"
                f"검색된 매뉴얼 근거 원문:\n{evidence_bundle}\n\n"
                "위 검색된 매뉴얼 근거 원문만을 바탕으로 현장 작업자가 즉시 수행할 "
                "권장 공정 조치 SOP를 불릿 목록으로 정리하십시오. "
                "모든 불릿 끝에는 반드시 해당 원문의 정확한 인용 태그 `[출처: 파일명 §섹션명]`을 붙이십시오."
            )
            llm_text, llm_mode = _call_optional_llm(llm_prompt)
            # Accept LLM output ONLY if it preserved at least one valid citation from retrieved chunks
            valid_citations = {c.citation for c in sop_chunks}
            if llm_text and llm_mode and any(cite in llm_text for cite in valid_citations):
                section_3_md = llm_text
                generation_mode = llm_mode
            else:
                section_3_md = deterministic_sec3
        else:
            section_3_md = deterministic_sec3

    # -----------------------------------------------------------------
    # Section ④: 참조 근거 원문
    # -----------------------------------------------------------------
    if not all_cited_chunks:
        section_4_md = (
            f"임계치(`{min_similarity:.2f}`) 이상으로 일치하는 참조 근거 청크가 없습니다 "
            f"(최고 유사도: `{best_similarity:.4f}`)."
        )
    else:
        sec4_lines: List[str] = []
        for rank, ch in enumerate(all_cited_chunks, start=1):
            excerpt_lines = [f"> {ln}" if ln.strip() else ">" for ln in ch.text.strip().splitlines()]
            excerpt_block = "\n".join(excerpt_lines)
            matched_str = ", ".join(ch.matched_terms[:8]) if ch.matched_terms else "-"
            sec4_lines.append(
                f"### 근거 {rank}. {ch.citation}\n"
                f"- **Chunk ID**: `{ch.chunk_id}` | **유사도**: `{ch.score:.4f}` "
                f"(TF-IDF `{ch.tfidf_cosine:.4f}`, BM25 `{ch.bm25_score:.4f}`) | "
                f"**매칭 키워드**: `{matched_str}`\n\n"
                f"{excerpt_block}\n"
            )
        section_4_md = "\n".join(sec4_lines).strip()

    # -----------------------------------------------------------------
    # Assemble Complete Markdown & Structured JSON Payload
    # -----------------------------------------------------------------
    generated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    full_markdown = "\n\n".join(
        [
            f"# SMT 멀티모달 XAI-RAG 공정 조치 리포트 (`{sample_id}`)",
            (
                f"> 생성 시각(UTC): `{generated_at}` | 생성 엔진: `{generation_mode}` | "
                f"최고 유사도: `{best_similarity:.4f}` (임계치 `{min_similarity:.2f}`)"
            ),
            "## ① 진단 요약 및 모달 신뢰도 (g_v / g_s) 해석",
            section_1_md,
            "## ② 시각 Grad-CAM 및 센서 ±σ 이상 징후",
            section_2_md,
            "## ③ 매뉴얼 기반 권장 공정 조치 SOP",
            section_3_md,
            "## ④ 참조 근거 원문",
            section_4_md,
        ]
    )

    citations = [ch.citation for ch in all_cited_chunks]
    report: Dict[str, Any] = {
        "sample_id": sample_id,
        "generated_at": generated_at,
        "generation_mode": generation_mode,
        "has_matching_sop": has_matching_sop,
        "no_match_notice": None if has_matching_sop else NO_MATCH_MESSAGE,
        "min_similarity": float(min_similarity),
        "best_similarity": round(float(best_similarity), 4),
        "query_plan": query_plan,
        "gate_analysis": gates_info,
        "citations": citations,
        "sop_actions": sop_action_items,
        "retrieved_chunks": [ch.to_dict() for ch in all_cited_chunks],
        "sections": {
            "section_1_summary": section_1_md,
            "section_2_xai_evidence": section_2_md,
            "section_3_sop_actions": section_3_md,
            "section_4_evidence_quotes": section_4_md,
        },
        "markdown": full_markdown,
    }

    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        md_path = out_root / f"{sample_id}_sop_report.md"
        json_path = out_root / f"{sample_id}_sop_report.json"
        md_path.write_text(full_markdown, encoding="utf-8")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        report["artifacts"] = {
            "markdown_path": str(md_path),
            "json_path": str(json_path),
        }

    return report


def generate_sop_from_query(
    query: str,
    retriever: SMTRAGRetriever,
    top_k: int = 3,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    use_llm: bool = False,
) -> Dict[str, Any]:
    """Run a direct manual query through the citation-grounded SOP engine.

    Useful for interactive dashboard search and out-of-manual hallucination checks.
    """
    diag = retriever.retrieve_with_diagnostics(
        query=query,
        top_k=top_k,
        min_score=min_similarity,
    )
    matches: List[RetrievedChunk] = list(diag["matches"])
    best_similarity = float(diag["best_raw_score"])
    has_match = len(matches) > 0
    generation_mode = "deterministic_template"

    if not has_match:
        sop_md = (
            f"> **[근거 미일치 경고] {NO_MATCH_MESSAGE}**\n>\n"
            f"> 질의(`{query}`)의 최고 유사도가 `{best_similarity:.4f}`로 임계치(`{min_similarity:.2f}`) 미만입니다. "
            "매뉴얼 근거가 없는 내용은 임의로 생성하지 않습니다."
        )
        evidence_md = (
            f"임계치(`{min_similarity:.2f}`) 이상으로 일치하는 매뉴얼 청크가 없습니다 "
            f"(최고 유사도: `{best_similarity:.4f}`)."
        )
    else:
        lines: List[str] = []
        for ch in matches:
            steps = _extract_sop_steps_from_chunk(ch, max_steps=5)
            lines.append(f"#### {ch.section_title} {ch.citation}")
            for step in steps:
                lines.append(f"- {step} {ch.citation}")
            lines.append("")
        sop_md = "\n".join(lines).strip()

        if use_llm:
            evidence_bundle = "\n\n".join(
                f"=== {c.citation} (유사도 {c.score:.4f}) ===\n{c.text}" for c in matches
            )
            llm_text, llm_mode = _call_optional_llm(
                f"사용자 질의: {query}\n\n검색된 매뉴얼 근거:\n{evidence_bundle}\n\n"
                "근거 원문만 인용하여 조치 절차를 정리하고 모든 항목에 `[출처: 파일명 §섹션명]`을 표기하십시오."
            )
            valid_citations = {c.citation for c in matches}
            if llm_text and llm_mode and any(cite in llm_text for cite in valid_citations):
                sop_md = llm_text
                generation_mode = llm_mode

        ev_lines: List[str] = []
        for rank, ch in enumerate(matches, start=1):
            quoted = "\n".join(f"> {ln}" if ln.strip() else ">" for ln in ch.text.strip().splitlines())
            ev_lines.append(
                f"### 근거 {rank}. {ch.citation} (유사도 `{ch.score:.4f}`)\n\n{quoted}\n"
            )
        evidence_md = "\n".join(ev_lines).strip()

    markdown = "\n\n".join(
        [
            f"# SMT 공정 매뉴얼 근거 검색 결과",
            f"- **질의**: `{query}` | **최고 유사도**: `{best_similarity:.4f}` (임계치 `{min_similarity:.2f}`)",
            "## 매뉴얼 기반 권장 조치 (SOP)",
            sop_md,
            "## 참조 근거 원문",
            evidence_md,
        ]
    )
    return {
        "query": query,
        "generation_mode": generation_mode,
        "has_matching_sop": has_match,
        "no_match_notice": None if has_match else NO_MATCH_MESSAGE,
        "min_similarity": float(min_similarity),
        "best_similarity": round(float(best_similarity), 4),
        "citations": [ch.citation for ch in matches],
        "retrieved_chunks": [ch.to_dict() for ch in matches],
        "markdown": markdown,
    }


# =====================================================================
# Standalone CLI Interface
# =====================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SMT Citation-Grounded XAI-to-SOP Report Generator"
    )
    parser.add_argument(
        "--xai_json",
        type=str,
        default=None,
        help="src/xai/gradcam.py가 생성한 XAI 요약 JSON 경로",
    )
    parser.add_argument(
        "--kb_dir",
        type=str,
        default="knowledge_base",
        help="매뉴얼 문서 디렉토리 경로 (기본: knowledge_base)",
    )
    parser.add_argument(
        "--index_path",
        type=str,
        default="outputs/rag_index.json",
        help="로컬 RAG 인덱스 JSON 경로 (기본: outputs/rag_index.json)",
    )
    parser.add_argument("--top_k", type=int, default=3, help="상위 검색 청크 수 (기본: 3)")
    parser.add_argument(
        "--min_similarity",
        type=float,
        default=DEFAULT_MIN_SIMILARITY,
        help="최소 유사도 임계치 (기본: 0.15)",
    )
    parser.add_argument(
        "--use_llm",
        action="store_true",
        help="GEMINI_API_KEY 또는 OPENAI_API_KEY가 설정된 경우 선택적 LLM 요약 활성화",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/rag_reports",
        help="리포트 Markdown/JSON 저장 디렉토리 (기본: outputs/rag_reports)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="합성 XAI 요약 JSON으로 4-섹션 SOP 리포트 생성을 오프라인 검증",
    )
    return parser


def _build_dryrun_xai_summary() -> Dict[str, Any]:
    return {
        "sample_id": "dryrun_short_sample",
        "prediction": {
            "pred_class": 1,
            "pred_label": "불량_납쇼트",
            "target_class": 1,
            "target_label": "불량_납쇼트",
            "probs": [0.06, 0.94],
            "confidence": 0.94,
        },
        "gates": {"g_v": 0.68, "g_s": 0.56},
        "visual_xai": {
            "overlay_path": "",
            "activation_threshold": 0.5,
            "activation_area_ratio": 0.184,
            "activation_area_percent": 18.4,
            "cam_mean": 0.241,
            "cam_max": 1.0,
            "peak_xy_norm": [0.46, 0.58],
            "active_bbox_norm": [0.31, 0.42, 0.62, 0.74],
        },
        "sensor_xai": {
            "features": ["temperature", "humidity", "vibration", "acceleration", "noise"],
            "seq_len": 5,
            "anomaly_sigma_threshold": 2.0,
            "most_deviated_sensor": "humidity",
            "max_abs_sigma": 2.8,
            "anomalous_sensors": ["humidity"],
            "sensors": {
                "temperature": {
                    "train_mean": 24.5,
                    "train_std": 0.8,
                    "sample_mean": 24.8,
                    "z_peak_signed": 0.62,
                    "z_abs_max": 0.62,
                    "z_peak_timestep": 3,
                    "direction": "normal",
                    "is_anomalous": False,
                    "formatted_sigma": "+0.62σ",
                },
                "humidity": {
                    "train_mean": 52.0,
                    "train_std": 1.0,
                    "sample_mean": 54.4,
                    "z_peak_signed": 2.8,
                    "z_abs_max": 2.8,
                    "z_peak_timestep": 2,
                    "direction": "high",
                    "is_anomalous": True,
                    "formatted_sigma": "+2.80σ",
                },
                "vibration": {
                    "train_mean": 0.30,
                    "train_std": 0.02,
                    "sample_mean": 0.305,
                    "z_peak_signed": 0.45,
                    "z_abs_max": 0.45,
                    "z_peak_timestep": 1,
                    "direction": "normal",
                    "is_anomalous": False,
                    "formatted_sigma": "+0.45σ",
                },
                "acceleration": {
                    "train_mean": 0.020,
                    "train_std": 0.003,
                    "sample_mean": 0.021,
                    "z_peak_signed": 0.50,
                    "z_abs_max": 0.50,
                    "z_peak_timestep": 4,
                    "direction": "normal",
                    "is_anomalous": False,
                    "formatted_sigma": "+0.50σ",
                },
                "noise": {
                    "train_mean": 68.0,
                    "train_std": 0.7,
                    "sample_mean": 68.3,
                    "z_peak_signed": 0.57,
                    "z_abs_max": 0.57,
                    "z_peak_timestep": 2,
                    "direction": "normal",
                    "is_anomalous": False,
                    "formatted_sigma": "+0.57σ",
                },
            },
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    idx_path: Optional[str] = (
        None if args.dry_run and args.index_path == "outputs/rag_index.json" else args.index_path
    )
    retriever = SMTRAGRetriever.from_knowledge_base(
        kb_dir=args.kb_dir,
        index_path=idx_path,
        auto_sync=True,
    )

    if args.dry_run and not args.xai_json:
        xai_input: Union[Dict[str, Any], str] = _build_dryrun_xai_summary()
    elif args.xai_json:
        xai_input = args.xai_json
    else:
        raise ValueError("--xai_json 경로를 지정하거나 --dry_run 모드를 사용하세요.")

    report = generate_sop_report(
        xai_summary=xai_input,
        retriever=retriever,
        top_k=int(args.top_k),
        min_similarity=float(args.min_similarity),
        use_llm=bool(args.use_llm),
        output_dir=args.output_dir,
    )
    print(
        f"[RAG SOP] sample={report['sample_id']} | mode={report['generation_mode']} | "
        f"matched={report['has_matching_sop']} | best_sim={report['best_similarity']:.4f} | "
        f"citations={len(report['citations'])}"
    )
    return report


if __name__ == "__main__":
    main()
