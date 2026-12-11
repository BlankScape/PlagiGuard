"""Chunk-level semantic similarity with Sentence-BERT (cosine similarity of embeddings).

* Documents are split into sentence windows (default 2 sentences); every window is
  embedded - there is no single embedding for a whole long document.
* For each window of Document A the best windows of Document B are found via cosine
  similarity; a greedy non-overlapping selection yields the passage pairs.
* S = Σ_pairs(sim ≥ τ) len(chunk_A)·sim / len(A)  - the similarity-weighted share of
  Document A that has a semantically close counterpart in Document B.
  It is a *similarity indicator*, not a calibrated probability of plagiarism.

If the Sentence-BERT model cannot be loaded this module raises ModelUnavailableError.
A TF-IDF cosine fallback is only used when ``allow_fallback=True`` and is then labelled
everywhere (backend name, UI banner, reports). It is never presented as Sentence-BERT.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .config import SBERT_MODEL
from .ner_extractor import ModelUnavailableError
from .preprocessing import Chunk, Sentence, content_tokens, make_chunks, normalize_whitespace


@dataclass
class SemanticBackend:
    name: str
    is_fallback: bool
    message: str = ""
    model: object = field(default=None, repr=False)
    encoder: Callable | None = field(default=None, repr=False)  # custom encoder (tests)


def load_semantic_backend(
    model_name: str = SBERT_MODEL, allow_fallback: bool = False
) -> SemanticBackend:
    """Load Sentence-BERT. Raises ModelUnavailableError if impossible and no fallback allowed."""
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        return SemanticBackend(f"Sentence-BERT ({model_name})", False, "Model loaded.", model)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {str(exc)[:200]}"
        msg = (
            f"Could not load the Sentence-BERT model '{model_name}' ({reason}). The first run needs "
            "internet access to download it (~90 MB); after that it is cached locally. "
            "Check your connection, or pre-download it with:  python -m src.download_models"
        )
        if allow_fallback:
            return SemanticBackend(
                "TF-IDF cosine FALLBACK (NOT Sentence-BERT)", True, "FALLBACK ACTIVE: " + msg
            )
        raise ModelUnavailableError(msg) from exc


def _embed(backend: SemanticBackend, texts_a: list[str], texts_b: list[str]):
    """Return (EA, EB) such that EA @ EB.T is a cosine-similarity matrix."""
    if backend.encoder is not None:
        ea = np.asarray(backend.encoder(texts_a), dtype=float)
        eb = np.asarray(backend.encoder(texts_b), dtype=float)
        ea /= np.linalg.norm(ea, axis=1, keepdims=True) + 1e-12
        eb /= np.linalg.norm(eb, axis=1, keepdims=True) + 1e-12
        return ea, eb
    if backend.model is not None:
        ea = backend.model.encode(texts_a, batch_size=64, convert_to_numpy=True,
                                  normalize_embeddings=True, show_progress_bar=False)
        eb = backend.model.encode(texts_b, batch_size=64, convert_to_numpy=True,
                                  normalize_embeddings=True, show_progress_bar=False)
        return ea, eb
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", ngram_range=(1, 2))
    vec.fit(texts_a + texts_b)
    return vec.transform(texts_a), vec.transform(texts_b)  # rows are L2-normalised


@dataclass
class PassagePair:
    text_a: str
    text_b: str
    similarity: float
    lexical_jaccard: float
    char_ratio: float
    match_type: str          # "lexical" | "semantic" | "weak"
    above_threshold: bool
    shared_words: list[str]
    reason: str
    sent_range_a: tuple[int, int]
    sent_range_b: tuple[int, int]


@dataclass
class SemanticResult:
    score: float = 0.0
    available: bool = False
    note: str = ""
    backend: str = ""
    is_fallback: bool = False
    threshold: float = 0.0
    n_chunks_a: int = 0
    n_chunks_b: int = 0
    n_related_pairs: int = 0
    coverage_a: float = 0.0
    coverage_b: float = 0.0
    n_lexical: int = 0
    n_semantic: int = 0
    pairs: list[PassagePair] = field(default_factory=list)


def _lexical_stats(a: str, b: str):
    ta, tb = content_tokens(a), content_tokens(b)
    jac = len(ta & tb) / len(ta | tb) if ta and tb else 0.0
    ratio = difflib.SequenceMatcher(None, a.lower(), b.lower(), autojunk=False).ratio() \
        if len(a) < 1500 and len(b) < 1500 else jac
    return jac, ratio, sorted(ta & tb)


def match_passages(
    sents_a: list[Sentence],
    sents_b: list[Sentence],
    backend: SemanticBackend,
    chunk_sentences: int = 2,
    pair_threshold: float = 0.65,
    fallback_pair_threshold: float = 0.40,
    top_pairs: int = 25,
    max_chunks: int = 1500,
) -> SemanticResult:
    tau = fallback_pair_threshold if backend.is_fallback else pair_threshold
    res = SemanticResult(backend=backend.name, is_fallback=backend.is_fallback, threshold=tau)
    ch_a = make_chunks(sents_a, chunk_sentences, max_chunks)
    ch_b = make_chunks(sents_b, chunk_sentences, max_chunks)
    res.n_chunks_a, res.n_chunks_b = len(ch_a), len(ch_b)
    if not ch_a or not ch_b:
        res.note = "Not enough text to form passages in one of the documents."
        return res
    res.available = True

    ea, eb = _embed(backend, [c.text for c in ch_a], [c.text for c in ch_b])
    sim = ea @ eb.T
    if hasattr(sim, "toarray"):
        sim = sim.toarray()
    sim = np.asarray(sim)

    # candidate pairs: best 3 partners of each A-chunk
    cands = []
    k = min(3, sim.shape[1])
    for i in range(sim.shape[0]):
        top = np.argpartition(-sim[i], k - 1)[:k]
        for j in top:
            cands.append((float(sim[i, j]), i, int(j)))
    cands.sort(key=lambda t: -t[0])

    used_a: set[int] = set()
    used_b: set[int] = set()
    selected = []
    floor = max(0.0, tau - 0.15)
    for s, i, j in cands:
        if s < floor:
            break
        ra = set(range(ch_a[i].s_start, ch_a[i].s_end + 1))
        rb = set(range(ch_b[j].s_start, ch_b[j].s_end + 1))
        if ra & used_a or rb & used_b:
            continue
        used_a |= ra
        used_b |= rb
        selected.append((s, i, j))

    total_a = max(1, sum(len(c.text) for c in _disjoint(ch_a)))
    total_b = max(1, sum(len(c.text) for c in _disjoint(ch_b)))
    num = cov_a = cov_b = 0.0
    for s, i, j in selected:
        above = s >= tau
        jac, ratio, shared = _lexical_stats(ch_a[i].text, ch_b[j].text)
        if above and (ratio >= 0.85 or jac >= 0.70):
            mtype = "lexical"
        elif above:
            mtype = "semantic"
        else:
            mtype = "weak"
        if above:
            num += len(ch_a[i].text) * s
            cov_a += len(ch_a[i].text)
            cov_b += len(ch_b[j].text)
            res.n_related_pairs += 1
            res.n_lexical += mtype == "lexical"
            res.n_semantic += mtype == "semantic"
        if mtype == "lexical":
            why = (f"Cosine {s:.2f} ≥ {tau:.2f} and high word overlap ({jac:.0%} content-word Jaccard, "
                   f"{ratio:.0%} character similarity): near-verbatim (lexical) match.")
        elif mtype == "semantic":
            why = (f"Cosine {s:.2f} ≥ {tau:.2f} but only {jac:.0%} content-word overlap: the wording differs "
                   "while the meaning is close (paraphrase-like / semantic match).")
        else:
            why = (f"Cosine {s:.2f} is below the threshold {tau:.2f}; shown for context only "
                   "(topical similarity, not counted).")
        res.pairs.append(PassagePair(
            ch_a[i].text, ch_b[j].text, round(s, 4), round(jac, 3), round(ratio, 3), mtype, above,
            shared, why, (ch_a[i].s_start, ch_a[i].s_end), (ch_b[j].s_start, ch_b[j].s_end)))
    res.pairs.sort(key=lambda p: -p.similarity)
    res.pairs = res.pairs[: max(top_pairs, res.n_related_pairs)]
    res.score = float(min(1.0, num / total_a))
    res.coverage_a = float(min(1.0, cov_a / total_a))
    res.coverage_b = float(min(1.0, cov_b / total_b))
    return res


def _disjoint(chunks: list[Chunk]) -> list[Chunk]:
    """Approximate the document length by non-overlapping chunks (greedy by sentence index)."""
    out, last = [], -1
    for c in chunks:
        if c.s_start > last:
            out.append(c)
            last = c.s_end
    return out


# --- highlighting (HTML) --------------------------------------------------------
def highlight_pair(text_a: str, text_b: str) -> tuple[str, str]:
    """Return HTML for both passages with shared content words wrapped in <mark>."""
    from html import escape

    shared = content_tokens(text_a) & content_tokens(text_b)

    def render(text: str) -> str:
        parts = re.split(r"([A-Za-z][A-Za-z\-']*|\d+)", text)
        out = []
        for p in parts:
            if p and p.lower() in shared:
                out.append(f"<mark>{escape(p)}</mark>")
            else:
                out.append(escape(p))
        return "".join(out)

    return render(normalize_whitespace(text_a)), render(normalize_whitespace(text_b))
