"""Knowledge Base Document Ingestion, Section Chunking, and Local Index Builder.

Scans a ``knowledge_base/`` directory for ``.md``, ``.txt``, and (when ``pypdf`` or
``pdfplumber`` is installed) ``.pdf`` manuals, splits each document into section-level
chunks with strict provenance metadata (``source_file``, ``section_title``, ``chunk_id``),
and builds an offline-ready TF-IDF + BM25 index persisted as JSON (default:
``outputs/rag_index.json``).

Users can simply drop additional ``.md``, ``.txt``, or ``.pdf`` manuals into
``knowledge_base/`` and re-run ingestion (or enable ``auto_sync=True`` in
``SMTRAGRetriever``) to index new procedures automatically.

CLI Usage
---------
Build index from ``knowledge_base/``::

    python -m src.rag.ingest --kb_dir knowledge_base --index_path outputs/rag_index.json

Dry-run verification::

    python -m src.rag.ingest --dry_run --kb_dir knowledge_base
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

SUPPORTED_KB_EXTENSIONS: Tuple[str, ...] = (".md", ".txt", ".pdf")
INDEX_SCHEMA_VERSION: str = "1.0.0"

# High-frequency Korean / English functional words excluded from lexical scoring
STOPWORDS: frozenset[str] = frozenset(
    {
        # Korean particles / generic connectors
        "및",
        "또는",
        "등",
        "수",
        "것",
        "때",
        "후",
        "전",
        "중",
        "내",
        "외",
        "간",
        "별",
        "시",
        "경우",
        "대한",
        "위한",
        "위해",
        "통해",
        "따라",
        "관련",
        "해당",
        "여부",
        "상태",
        "한다",
        "된다",
        "있다",
        "없다",
        "하며",
        "하고",
        "하여",
        "되는",
        "있는",
        "없는",
        "으로",
        "에서",
        "까지",
        "부터",
        "보다",
        "이상",
        "이하",
        "미만",
        "초과",
        # English functional words
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "are",
        "was",
        "were",
        "not",
        "can",
        "may",
        "into",
        "than",
        "when",
        "such",
        "only",
    }
)

# Ordered longest-first so compound suffixes (e.g., "에서는") strip before shorter ones
_KOREAN_SUFFIXES: Tuple[str, ...] = (
    "에서는",
    "으로는",
    "에서의",
    "으로의",
    "에서는",
    "에서",
    "으로",
    "까지",
    "부터",
    "에게",
    "처럼",
    "보다",
    "이나",
    "이며",
    "이고",
    "이면",
    "은",
    "는",
    "이",
    "가",
    "을",
    "를",
    "의",
    "에",
    "로",
    "와",
    "과",
    "도",
    "만",
)

_TOKEN_PATTERN = re.compile(
    r"[+-]?\d+(?:\.\d+)?σ|[a-zA-Z0-9]+(?:_[a-zA-Z0-9]+)+|[a-zA-Z][a-zA-Z0-9-]*|[가-힣]+(?:_[가-힣]+)*"
)
_HANGUL_ONLY = re.compile(r"^[가-힣]+$")
_MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(.*\S)\s*$")
_TXT_HEADING_RE = re.compile(r"^(?:\[(.+?)\]|#{1,3}\s+(.+)|={3,}\s*(.+?)\s*={3,})$")


def _strip_korean_suffix(word: str) -> Optional[str]:
    """Return stem if ``word`` ends with a common Korean postposition and stem length >= 2."""
    if len(word) < 3 or not _HANGUL_ONLY.match(word):
        return None
    for suffix in _KOREAN_SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 2:
            return word[: -len(suffix)]
    return None


def _normalize_sigma_token(tok: str) -> List[str]:
    """Map concrete z-score strings (e.g., ``+2.8σ``, ``-3.1σ``, ``+2.0σ``) to canonical bands."""
    raw = tok[:-1]  # strip trailing 'σ'
    try:
        val = float(raw)
    except ValueError:
        return [tok]

    sign = "+" if raw.startswith("+") else ("-" if raw.startswith("-") else "")
    abs_val = abs(val)
    out: List[str] = []
    if abs_val >= 3.0:
        out.append("3σ")
        if sign:
            out.append(f"{sign}3σ")
        out.append("2σ")
        if sign:
            out.append(f"{sign}2σ")
    elif abs_val >= 2.0:
        out.append("2σ")
        if sign:
            out.append(f"{sign}2σ")
    elif abs_val >= 1.5:
        out.append("1.5σ")
    else:
        out.append("normal_sigma")
    return out


def tokenize_text(text: str) -> List[str]:
    """Tokenize mixed Korean/English SMT technical text into normalized lexical terms.

    Preserves important technical identifiers (e.g., ``g_v``, ``g_s``, ``temperature``,
    ``reflow``), normalizes concrete ``±σ`` z-scores into canonical threshold bands
    (``+2σ``, ``-2σ``, ``+3σ``, ``-3σ``), decomposes underscore-joined AI-Hub labels
    (e.g., ``불량_납쇼트`` -> ``불량``, ``납쇼트``), and adds suffix-stripped Korean
    noun stems for robust offline recall.
    """
    if not text:
        return []

    lowered = text.lower()
    raw_matches = _TOKEN_PATTERN.findall(lowered)
    tokens: List[str] = []

    for tok in raw_matches:
        tok = tok.strip("-_")
        if not tok:
            continue

        # Normalize sigma markers (e.g., "+2.8σ" -> ["2σ", "+2σ"])
        if tok.endswith("σ"):
            tokens.extend(_normalize_sigma_token(tok))
            continue

        if "_" in tok:
            # Preserve exact gate identifiers ("g_v", "g_s") as atomic tokens
            if tok in ("g_v", "g_s"):
                tokens.append(tok)
                continue
            # Split underscore compounds (e.g., "불량_납쇼트", "cold_solder")
            for part in tok.split("_"):
                if part and part not in STOPWORDS and len(part) >= 2:
                    tokens.append(part)
                    stem = _strip_korean_suffix(part)
                    if stem and stem not in STOPWORDS and stem != part:
                        tokens.append(stem)
            continue

        if "-" in tok:
            if tok not in STOPWORDS and len(tok) >= 2:
                tokens.append(tok)
            for part in tok.split("-"):
                if part and part not in STOPWORDS and len(part) >= 2:
                    tokens.append(part)
            continue

        if len(tok) < 2 or tok in STOPWORDS:
            continue

        tokens.append(tok)
        stem = _strip_korean_suffix(tok)
        if stem and stem not in STOPWORDS and stem != tok:
            tokens.append(stem)

    return tokens


def extract_hangul_bigrams(text: str) -> List[str]:
    """Extract character 2-grams from Hangul tokens of length >= 2.

    Enables matching Korean compound SMT defect terms regardless of spacing
    (e.g., ``납쇼트`` vs ``쇼트``, ``위치이탈`` vs ``위치 이탈``, ``납부족`` vs ``부족``).
    """
    if not text:
        return []
    hangul_words = re.findall(r"[가-힣]{2,}", text)
    bigrams: List[str] = []
    for word in hangul_words:
        if word in STOPWORDS:
            continue
        stem = _strip_korean_suffix(word) or word
        target = stem if len(stem) >= 2 else word
        for i in range(len(target) - 1):
            bg = target[i : i + 2]
            if bg not in STOPWORDS:
                bigrams.append(bg)
    return bigrams


def _split_long_text(
    text: str,
    max_chunk_chars: int = 2200,
    overlap_chars: int = 200,
) -> List[str]:
    """Split an oversized section on paragraph boundaries with optional overlap."""
    cleaned = text.strip()
    if len(cleaned) <= max_chunk_chars:
        return [cleaned] if cleaned else []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        if not current:
            current = para
        elif len(current) + 2 + len(para) <= max_chunk_chars:
            current = f"{current}\n\n{para}"
        else:
            chunks.append(current)
            if overlap_chars > 0 and len(current) > overlap_chars:
                tail = current[-overlap_chars:].lstrip()
                current = f"{tail}\n\n{para}" if len(tail) + 2 + len(para) <= max_chunk_chars else para
            else:
                current = para

    if current:
        chunks.append(current)

    # Fallback hard split if a single paragraph exceeded max_chunk_chars
    final_chunks: List[str] = []
    step = max(max_chunk_chars - overlap_chars, 200)
    for ch in chunks:
        if len(ch) <= max_chunk_chars:
            final_chunks.append(ch)
        else:
            for start in range(0, len(ch), step):
                part = ch[start : start + max_chunk_chars].strip()
                if part:
                    final_chunks.append(part)
                if start + max_chunk_chars >= len(ch):
                    break
    return final_chunks


def _chunk_markdown_document(
    content: str,
    source_file: str,
    max_chunk_chars: int = 2200,
    overlap_chars: int = 200,
) -> List[Dict[str, Any]]:
    """Split a Markdown manual into section-level chunks using ``##`` headings.

    Preserves ``###`` subheadings inside each ``##`` section so that a defect's
    definition, root causes, and SOP steps remain cohesive inside one citable section
    unless the section exceeds ``max_chunk_chars``.
    """
    lines = content.splitlines()
    doc_title = Path(source_file).stem
    sections: List[Tuple[str, List[str]]] = []
    current_title: Optional[str] = None
    current_lines: List[str] = []

    for line in lines:
        m = _MD_HEADING_RE.match(line)
        if m:
            level = len(m.group(1))
            heading = m.group(2).strip()
            if level == 1:
                doc_title = heading
                if current_title is None:
                    continue
            if level == 2:
                if current_title is not None and any(ln.strip() for ln in current_lines):
                    sections.append((current_title, current_lines))
                current_title = heading
                current_lines = []
                continue
        if current_title is None:
            # Capture pre-section text only if the document has no ## headings at all
            current_lines.append(line)
        else:
            current_lines.append(line)

    if current_title is not None and any(ln.strip() for ln in current_lines):
        sections.append((current_title, current_lines))
    elif not sections and any(ln.strip() for ln in current_lines):
        sections.append((doc_title, current_lines))

    stem = Path(source_file).stem
    chunks: List[Dict[str, Any]] = []
    for sec_idx, (sec_title, sec_lines) in enumerate(sections, start=1):
        body = "\n".join(sec_lines).strip()
        # Drop pure horizontal rules or empty sections
        body_no_hr = re.sub(r"^[-_*]{3,}\s*$", "", body, flags=re.MULTILINE).strip()
        if not body_no_hr:
            continue
        sub_texts = _split_long_text(
            body_no_hr,
            max_chunk_chars=max_chunk_chars,
            overlap_chars=overlap_chars,
        )
        for sub_idx, sub_text in enumerate(sub_texts):
            chunks.append(
                {
                    "chunk_id": f"{stem}__sec{sec_idx:02d}__c{sub_idx:02d}",
                    "source_file": source_file,
                    "section_title": sec_title,
                    "text": sub_text,
                    "file_type": "md",
                }
            )
    return chunks


def _chunk_text_document(
    content: str,
    source_file: str,
    max_chunk_chars: int = 2200,
    overlap_chars: int = 200,
) -> List[Dict[str, Any]]:
    """Split a plain-text manual into section-level chunks."""
    lines = content.splitlines()
    sections: List[Tuple[str, List[str]]] = []
    current_title = f"{Path(source_file).stem} (Section 1)"
    current_lines: List[str] = []
    sec_counter = 1

    for line in lines:
        stripped = line.strip()
        m = _TXT_HEADING_RE.match(stripped)
        if m and len(stripped) <= 120:
            if any(ln.strip() for ln in current_lines):
                sections.append((current_title, current_lines))
                sec_counter += 1
            current_title = (m.group(1) or m.group(2) or m.group(3) or f"Section {sec_counter}").strip()
            current_lines = []
        else:
            current_lines.append(line)

    if any(ln.strip() for ln in current_lines):
        sections.append((current_title, current_lines))

    stem = Path(source_file).stem
    chunks: List[Dict[str, Any]] = []
    for sec_idx, (sec_title, sec_lines) in enumerate(sections, start=1):
        body = "\n".join(sec_lines).strip()
        if not body:
            continue
        for sub_idx, sub_text in enumerate(
            _split_long_text(body, max_chunk_chars=max_chunk_chars, overlap_chars=overlap_chars)
        ):
            chunks.append(
                {
                    "chunk_id": f"{stem}__sec{sec_idx:02d}__c{sub_idx:02d}",
                    "source_file": source_file,
                    "section_title": sec_title,
                    "text": sub_text,
                    "file_type": "txt",
                }
            )
    return chunks


def _extract_pdf_pages(pdf_path: Path) -> List[Tuple[str, str]]:
    """Extract ``(section_title, page_text)`` pairs from a PDF using pypdf or pdfplumber."""
    try:
        import pypdf  # type: ignore[import-not-found]

        reader = pypdf.PdfReader(str(pdf_path))
        pages: List[Tuple[str, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append((f"Page {idx}", txt))
        return pages
    except ImportError:
        pass

    try:
        import pdfplumber  # type: ignore[import-not-found]

        pages = []
        with pdfplumber.open(str(pdf_path)) as pdf:
            for idx, page in enumerate(pdf.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    pages.append((f"Page {idx}", txt))
        return pages
    except ImportError as exc:
        raise RuntimeError(
            f"PDF 파일({pdf_path.name})을 파싱하려면 'pypdf' 또는 'pdfplumber'를 설치하세요."
        ) from exc


def _chunk_pdf_document(
    pdf_path: Path,
    source_file: str,
    max_chunk_chars: int = 2200,
    overlap_chars: int = 200,
) -> List[Dict[str, Any]]:
    """Extract and chunk a PDF document page by page."""
    pages = _extract_pdf_pages(pdf_path)
    stem = Path(source_file).stem
    chunks: List[Dict[str, Any]] = []
    for page_idx, (sec_title, page_text) in enumerate(pages, start=1):
        for sub_idx, sub_text in enumerate(
            _split_long_text(
                page_text,
                max_chunk_chars=max_chunk_chars,
                overlap_chars=overlap_chars,
            )
        ):
            chunks.append(
                {
                    "chunk_id": f"{stem}__p{page_idx:03d}__c{sub_idx:02d}",
                    "source_file": source_file,
                    "section_title": sec_title,
                    "text": sub_text,
                    "file_type": "pdf",
                }
            )
    return chunks


def scan_knowledge_base_files(kb_dir: Union[str, Path]) -> Tuple[List[Path], Dict[str, Dict[str, int]]]:
    """Discover all supported manual files under ``kb_dir`` and capture mtime/size manifest."""
    root = Path(kb_dir)
    if not root.exists():
        raise FileNotFoundError(f"지식 베이스 디렉토리를 찾을 수 없습니다: {root}")

    files: List[Path] = []
    manifest: Dict[str, Dict[str, int]] = {}
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if fname.startswith("."):
                continue
            fpath = Path(dirpath) / fname
            if fpath.suffix.lower() in SUPPORTED_KB_EXTENSIONS:
                files.append(fpath)

    files.sort(key=lambda p: p.relative_to(root).as_posix())
    for fpath in files:
        rel = fpath.relative_to(root).as_posix()
        st = fpath.stat()
        manifest[rel] = {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
    return files, manifest


def ingest_knowledge_base(
    kb_dir: Union[str, Path] = "knowledge_base",
    index_path: Optional[Union[str, Path]] = "outputs/rag_index.json",
    max_chunk_chars: int = 2200,
    overlap_chars: int = 200,
    title_weight: float = 2.0,
    embedding_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
    strict_pdf: bool = False,
) -> Dict[str, Any]:
    """Parse, section-chunk, and build a local TF-IDF/BM25 RAG index from ``kb_dir``.

    Args:
        kb_dir: Directory containing SMT manuals (``.md``, ``.txt``, ``.pdf``).
        index_path: Output JSON path for persisting the built index (``None`` to skip writing).
        max_chunk_chars: Maximum characters per chunk before paragraph subdivision.
        overlap_chars: Overlap characters when subdividing long sections.
        title_weight: Weight multiplier applied to section heading terms in TF vectors.
        embedding_fn: Optional callable ``(List[str]) -> List[List[float]]`` to store
            dense embeddings alongside the offline TF-IDF/BM25 index.
        strict_pdf: If ``True``, raise when a ``.pdf`` file exists without ``pypdf``/``pdfplumber``;
            otherwise record a warning in ``skipped_files``.

    Returns:
        Index payload dictionary persisted to ``index_path``.
    """
    kb_root = Path(kb_dir)
    files, manifest = scan_knowledge_base_files(kb_root)
    if not files:
        raise RuntimeError(
            f"색인할 문서({', '.join(SUPPORTED_KB_EXTENSIONS)})가 없습니다: {kb_root}"
        )

    raw_chunks: List[Dict[str, Any]] = []
    skipped_files: List[Dict[str, str]] = []
    indexed_files: List[str] = []

    for fpath in files:
        rel = fpath.relative_to(kb_root).as_posix()
        ext = fpath.suffix.lower()
        try:
            if ext == ".md":
                content = fpath.read_text(encoding="utf-8")
                doc_chunks = _chunk_markdown_document(
                    content=content,
                    source_file=rel,
                    max_chunk_chars=max_chunk_chars,
                    overlap_chars=overlap_chars,
                )
            elif ext == ".txt":
                content = fpath.read_text(encoding="utf-8")
                doc_chunks = _chunk_text_document(
                    content=content,
                    source_file=rel,
                    max_chunk_chars=max_chunk_chars,
                    overlap_chars=overlap_chars,
                )
            elif ext == ".pdf":
                doc_chunks = _chunk_pdf_document(
                    pdf_path=fpath,
                    source_file=rel,
                    max_chunk_chars=max_chunk_chars,
                    overlap_chars=overlap_chars,
                )
            else:
                continue
        except RuntimeError as exc:
            if strict_pdf:
                raise
            skipped_files.append({"source_file": rel, "reason": str(exc)})
            continue

        if doc_chunks:
            indexed_files.append(rel)
            raw_chunks.extend(doc_chunks)

    if not raw_chunks:
        raise RuntimeError(f"유효한 텍스트 청크를 추출하지 못했습니다: {kb_root}")

    # 1. Tokenize chunks and gather document frequencies (word terms & Hangul bigrams)
    num_chunks = len(raw_chunks)
    term_df: Counter[str] = Counter()
    bigram_df: Counter[str] = Counter()
    total_doc_len = 0

    tokenized_chunks: List[Dict[str, Any]] = []
    for ch in raw_chunks:
        title_tokens = tokenize_text(ch["section_title"])
        body_tokens = tokenize_text(ch["text"])

        # Combine weighted term frequencies (heading terms receive title_weight)
        tf: Dict[str, float] = {}
        for t in body_tokens:
            tf[t] = tf.get(t, 0.0) + 1.0
        for t in title_tokens:
            tf[t] = tf.get(t, 0.0) + float(title_weight)

        title_bigrams = extract_hangul_bigrams(ch["section_title"])
        body_bigrams = extract_hangul_bigrams(ch["text"])
        bg_tf: Dict[str, float] = {}
        for bg in body_bigrams:
            bg_tf[bg] = bg_tf.get(bg, 0.0) + 1.0
        for bg in title_bigrams:
            bg_tf[bg] = bg_tf.get(bg, 0.0) + float(title_weight)

        doc_len = len(body_tokens) + len(title_tokens)
        total_doc_len += doc_len

        for term in tf:
            term_df[term] += 1
        for bg in bg_tf:
            bigram_df[bg] += 1

        tokenized_chunks.append(
            {
                **ch,
                "char_count": len(ch["text"]),
                "token_count": doc_len,
                "title_tokens": sorted(set(title_tokens)),
                "term_freqs": {k: round(v, 4) for k, v in tf.items()},
                "bigram_freqs": {k: round(v, 4) for k, v in bg_tf.items()},
            }
        )

    # 2. Compute smooth IDF tables (always strictly positive)
    idf: Dict[str, float] = {
        term: round(math.log((num_chunks + 1.0) / (df + 1.0)) + 1.0, 6)
        for term, df in term_df.items()
    }
    bigram_idf: Dict[str, float] = {
        bg: round(math.log((num_chunks + 1.0) / (df + 1.0)) + 1.0, 6)
        for bg, df in bigram_df.items()
    }
    avg_doc_len = float(total_doc_len) / max(num_chunks, 1)

    # 3. Precompute L2 norms for fast sublinear TF-IDF cosine similarity
    for ch in tokenized_chunks:
        w_sq = 0.0
        for term, freq in ch["term_freqs"].items():
            w = (1.0 + math.log(freq)) * idf[term]
            w_sq += w * w
        ch["tfidf_norm"] = round(math.sqrt(w_sq), 6)

        bg_sq = 0.0
        for bg, freq in ch["bigram_freqs"].items():
            w = (1.0 + math.log(freq)) * bigram_idf[bg]
            bg_sq += w * w
        ch["bigram_tfidf_norm"] = round(math.sqrt(bg_sq), 6)

    # 4. Optional dense embeddings extension
    embeddings: Optional[List[List[float]]] = None
    if embedding_fn is not None:
        texts_for_embed = [f"{c['section_title']}\n{c['text']}" for c in tokenized_chunks]
        raw_vecs = embedding_fn(texts_for_embed)
        if len(raw_vecs) != num_chunks:
            raise ValueError(
                f"embedding_fn 반환 길이({len(raw_vecs)})가 청크 수({num_chunks})와 다릅니다."
            )
        embeddings = []
        for vec in raw_vecs:
            norm = math.sqrt(sum(float(x) * float(x) for x in vec)) or 1.0
            embeddings.append([round(float(x) / norm, 6) for x in vec])

    index_payload: Dict[str, Any] = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "knowledge_base_dir": kb_root.as_posix(),
        "title_weight": float(title_weight),
        "num_documents": len(indexed_files),
        "num_chunks": num_chunks,
        "avg_doc_len": round(avg_doc_len, 4),
        "indexed_files": indexed_files,
        "skipped_files": skipped_files,
        "file_manifest": manifest,
        "idf": idf,
        "bigram_idf": bigram_idf,
        "chunks": tokenized_chunks,
        "has_embeddings": embeddings is not None,
        "embeddings": embeddings,
    }

    if index_path is not None:
        out_path = Path(index_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(index_payload, f, indent=2, ensure_ascii=False)

    return index_payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SMT Knowledge Base Ingestion & Local TF-IDF/BM25 Index Builder"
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
        help="생성할 로컬 RAG 인덱스 JSON 경로 (기본: outputs/rag_index.json)",
    )
    parser.add_argument(
        "--max_chunk_chars",
        type=int,
        default=2200,
        help="단일 청크 최대 문자 수 (기본: 2200)",
    )
    parser.add_argument(
        "--overlap_chars",
        type=int,
        default=200,
        help="긴 섹션 분할 시 문자 중첩 길이 (기본: 200)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="지식 베이스 인덱싱을 검증하고 요약 통계 출력",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    target_index: Optional[str] = None if args.dry_run and args.index_path == "outputs/rag_index.json" else args.index_path
    payload = ingest_knowledge_base(
        kb_dir=args.kb_dir,
        index_path=target_index,
        max_chunk_chars=int(args.max_chunk_chars),
        overlap_chars=int(args.overlap_chars),
    )
    print(
        f"[RAG Ingest] documents={payload['num_documents']} | "
        f"chunks={payload['num_chunks']} | vocab={len(payload['idf'])} | "
        f"saved={target_index or '(in-memory dry_run)'}"
    )
    return payload


if __name__ == "__main__":
    main()
