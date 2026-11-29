"""Phase 2/4 RAG Module for Citation-Grounded SMT XAI-to-SOP Diagnosis."""

from src.rag.ingest import (
    INDEX_SCHEMA_VERSION,
    SUPPORTED_KB_EXTENSIONS,
    extract_hangul_bigrams,
    ingest_knowledge_base,
    scan_knowledge_base_files,
    tokenize_text,
)
from src.rag.retriever import (
    DEFAULT_MIN_SIMILARITY,
    RetrievedChunk,
    SMTRAGRetriever,
    format_citation,
)
from src.rag.sop_generator import (
    NO_MATCH_MESSAGE,
    analyze_gate_weights,
    classify_sigma_band,
    describe_peak_region,
    generate_sop_from_query,
    generate_sop_report,
)

__all__ = [
    "DEFAULT_MIN_SIMILARITY",
    "INDEX_SCHEMA_VERSION",
    "NO_MATCH_MESSAGE",
    "RetrievedChunk",
    "SMTRAGRetriever",
    "SUPPORTED_KB_EXTENSIONS",
    "analyze_gate_weights",
    "classify_sigma_band",
    "describe_peak_region",
    "extract_hangul_bigrams",
    "format_citation",
    "generate_sop_from_query",
    "generate_sop_report",
    "ingest_knowledge_base",
    "scan_knowledge_base_files",
    "tokenize_text",
]
