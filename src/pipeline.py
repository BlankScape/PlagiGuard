"""End-to-end analysis pipeline: parse -> preprocess -> NER / citations / semantic -> fusion."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from .citation_extractor import CitationData, extract_citations
from .citation_matcher import CitationMatchResult, match_citations
from .config import MIN_WORDS, AnalysisSettings
from .document_parser import ParsedDocument
from .entity_matcher import EntityResult, match_entities
from .ner_extractor import Entity, NERBackend, extract_entities
from .preprocessing import clean_text, segment, split_references
from .score_fusion import FusionResult, fuse
from .semantic_matcher import SemanticBackend, SemanticResult, match_passages


class AnalysisError(Exception):
    """Raised for unusable inputs (empty / too short documents)."""


@dataclass
class DocStats:
    filename: str
    size_bytes: int
    words: int
    sentences: int
    paragraphs: int
    has_reference_section: bool


@dataclass
class AnalysisResult:
    timestamp: str
    doc_a: DocStats
    doc_b: DocStats
    settings: dict
    ner_backend: str
    ner_is_fallback: bool
    semantic_backend: str
    semantic_is_fallback: bool
    entity: EntityResult
    citation: CitationMatchResult
    semantic: SemanticResult
    fusion: FusionResult
    cit_data_a: CitationData
    cit_data_b: CitationData
    n_entities_a: int
    n_entities_b: int
    warnings: list[str] = field(default_factory=list)
    timings: dict = field(default_factory=dict)


@dataclass
class _Prepared:
    stats: DocStats
    body: str
    refs: str
    sentences: list


def prepare(doc: ParsedDocument) -> _Prepared:
    text = clean_text(doc.text)
    if len(text.split()) < MIN_WORDS:
        raise AnalysisError(
            f"'{doc.filename}' contains too little text ({len(text.split())} words; at least "
            f"{MIN_WORDS} are required)."
            + (" It may be a scanned PDF without a text layer." if doc.extension == ".pdf" else "")
        )
    body, refs = split_references(text)
    sentences = segment(body)
    paragraphs = (sentences[-1].para_idx + 1) if sentences else 0
    stats = DocStats(doc.filename, doc.size_bytes, len(body.split()), len(sentences), paragraphs,
                     bool(refs.strip()))
    return _Prepared(stats, body, refs, sentences)


def analyze(
    doc_a: ParsedDocument,
    doc_b: ParsedDocument,
    settings: AnalysisSettings,
    ner_backend: NERBackend,
    semantic_backend: SemanticBackend,
    progress: Callable[[float, str], None] | None = None,
) -> AnalysisResult:
    """Run the three detectors and fuse them. All reported values come from this pipeline."""
    def tick(frac: float, msg: str):
        if progress:
            progress(frac, msg)

    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    tick(0.05, "Preprocessing documents…")
    pa, pb = prepare(doc_a), prepare(doc_b)
    timings["preprocess"] = time.perf_counter() - t0

    # --- NER ------------------------------------------------------------------
    tick(0.20, "Extracting named entities…")
    t = time.perf_counter()
    ents_a: list[Entity] = extract_entities(pa.sentences, ner_backend)
    ents_b: list[Entity] = extract_entities(pb.sentences, ner_backend)
    timings["ner_extract"] = time.perf_counter() - t
    tick(0.40, "Matching entities…")
    t = time.perf_counter()
    entity = match_entities(ents_a, ents_b, settings.entity_smoothing, settings.entity_support_threshold)
    timings["entity_match"] = time.perf_counter() - t

    # --- citations -------------------------------------------------------------
    tick(0.50, "Extracting and matching citations…")
    t = time.perf_counter()
    cit_a = extract_citations(pa.body, pa.sentences, pa.refs)
    cit_b = extract_citations(pb.body, pb.sentences, pb.refs)
    citation = match_citations(cit_a, cit_b)
    timings["citation"] = time.perf_counter() - t

    # --- semantic --------------------------------------------------------------
    tick(0.65, f"Computing semantic similarity ({semantic_backend.name})…")
    t = time.perf_counter()
    semantic = match_passages(
        pa.sentences, pb.sentences, semantic_backend,
        chunk_sentences=settings.chunk_sentences,
        pair_threshold=settings.pair_threshold,
        fallback_pair_threshold=settings.fallback_pair_threshold,
        top_pairs=settings.top_pairs,
        max_chunks=settings.max_chunks,
    )
    timings["semantic"] = time.perf_counter() - t

    # --- fusion ----------------------------------------------------------------
    tick(0.92, "Fusing scores…")
    fusion = fuse(
        entity.score if entity.available else None,
        citation.score if citation.available else None,
        semantic.score if semantic.available else None,
        (settings.w_entity, settings.w_citation, settings.w_semantic),
        settings.flag_threshold,
        settings.renormalize_missing,
    )
    timings["total"] = time.perf_counter() - t0

    warnings = [f"Doc A: {w}" for w in doc_a.warnings] + [f"Doc B: {w}" for w in doc_b.warnings]
    for backend_name, is_fb, msg in (
        (ner_backend.name, ner_backend.is_fallback, ner_backend.message),
        (semantic_backend.name, semantic_backend.is_fallback, semantic_backend.message),
    ):
        if is_fb:
            warnings.append(f"FALLBACK in use: {backend_name}. {msg}")
    if entity.note:
        warnings.append(entity.note)
    if citation.note:
        warnings.append(citation.note)
    if semantic.note:
        warnings.append(semantic.note)
    warnings += citation.warnings
    tick(1.0, "Done")

    return AnalysisResult(
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        doc_a=pa.stats, doc_b=pb.stats, settings=settings.to_dict(),
        ner_backend=ner_backend.name, ner_is_fallback=ner_backend.is_fallback,
        semantic_backend=semantic_backend.name, semantic_is_fallback=semantic_backend.is_fallback,
        entity=entity, citation=citation, semantic=semantic, fusion=fusion,
        cit_data_a=cit_a, cit_data_b=cit_b,
        n_entities_a=len(ents_a), n_entities_b=len(ents_b),
        warnings=warnings, timings=timings,
    )
