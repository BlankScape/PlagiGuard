"""Text cleaning, reference-section splitting, sentence segmentation and chunking."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOPWORDS = frozenset(ENGLISH_STOP_WORDS)

# --- citation markers (shared with citation_extractor) -----------------------
NUM_CITATION_RE = re.compile(r"\[\s*\d{1,3}\s*(?:[,;–—\-]\s*\d{1,3}\s*)*\]")
_YEAR = r"(?:19|20)\d{2}[a-z]?"
PAREN_AUTHOR_YEAR_RE = re.compile(r"\([^()]{0,200}?\b" + _YEAR + r"\b[^()]{0,120}?\)")

REFERENCE_HEADING_RE = re.compile(
    r"^[ \t]*(?:\d+\.?[ \t]*|[IVX]+\.?[ \t]*)?(references|reference list|bibliography|works cited|"
    r"literature cited|sources)[ \t]*:?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)


def clean_text(text: str) -> str:
    """Normalise unicode/whitespace while preserving paragraph breaks."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "")  # soft hyphen
    text = re.sub(r"-\n(?=[a-z])", "", text)  # de-hyphenate line-wrapped words
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_whitespace(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def split_references(text: str) -> tuple[str, str]:
    """Split *text* into (body, reference_section). The reference section may be empty."""
    matches = list(REFERENCE_HEADING_RE.finditer(text))
    for m in reversed(matches):
        # Use the last heading that leaves some body text before it.
        if m.start() > 0 and len(text[: m.start()].split()) >= 10:
            return text[: m.start()].rstrip(), text[m.end():].strip()
    return text, ""


def strip_citation_markers(text: str) -> str:
    """Remove numeric and parenthetical author-year markers (for lexical/semantic comparison)."""
    text = NUM_CITATION_RE.sub(" ", text)
    text = PAREN_AUTHOR_YEAR_RE.sub(" ", text)
    return normalize_whitespace(text)


# --- sentence segmentation ---------------------------------------------------
_ABBREVIATIONS = [
    "et al.", "e.g.", "i.e.", "Fig.", "Figs.", "Eq.", "Eqs.", "Dr.", "Prof.", "Mr.", "Mrs.", "Ms.",
    "vs.", "No.", "Vol.", "pp.", "approx.", "Inc.", "Ltd.", "Co.", "Univ.", "Proc.", "Sec.", "cf.",
    "ca.", "St.",
]
_ABBR_RE = re.compile("|".join(re.escape(a) for a in _ABBREVIATIONS))
_INITIAL_RE = re.compile(r"\b([A-Z])\.(?=\s*[A-Z\-])")
_BOUNDARY_RE = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")
_PROTECT = "\u0001"


@dataclass
class Sentence:
    text: str
    start: int   # char offset in the body text
    end: int
    para_idx: int


def _protect(s: str) -> str:
    s = _ABBR_RE.sub(lambda m: m.group(0).replace(".", _PROTECT), s)
    return _INITIAL_RE.sub(lambda m: m.group(1) + _PROTECT, s)


def segment(text: str) -> list[Sentence]:
    """Split text into sentences with offsets and paragraph indices."""
    sentences: list[Sentence] = []
    para_idx = -1
    for pm in re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*", text):
        para = pm.group(0)
        if not para.strip():
            continue
        para_idx += 1
        protected = _protect(para)
        last = 0
        cuts = [m.end() for m in _BOUNDARY_RE.finditer(protected)]
        for cut in cuts + [len(para)]:
            raw = para[last:cut]
            stripped = raw.strip()
            if stripped:
                lead = len(raw) - len(raw.lstrip())
                start = pm.start() + last + lead
                sentences.append(
                    Sentence(normalize_whitespace(stripped), start, start + len(stripped), para_idx)
                )
            last = cut
    return sentences


# --- chunking ----------------------------------------------------------------
@dataclass
class Chunk:
    text: str
    s_start: int  # first sentence index (inclusive)
    s_end: int    # last sentence index (inclusive)
    para_idx: int


def make_chunks(
    sentences: list[Sentence], size: int = 2, max_chunks: int = 1500, min_chars: int = 25
) -> list[Chunk]:
    """Build overlapping windows of *size* sentences. Stride grows if there are too many."""
    n = len(sentences)
    if n == 0:
        return []
    size = max(1, size)
    stride = 1
    if n > max_chunks:
        stride = -(-n // max_chunks)  # ceil
    chunks: list[Chunk] = []
    for i in range(0, n, stride):
        j = min(n - 1, i + size - 1)
        text = " ".join(strip_citation_markers(s.text) for s in sentences[i : j + 1]).strip()
        if len(text) >= min_chars:
            chunks.append(Chunk(text, i, j, sentences[i].para_idx))
    return chunks


_WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-']{2,}|\d{2,}")


def content_tokens(text: str) -> set[str]:
    """Lower-cased content words (stop-words removed) for lexical overlap measures."""
    return {w.lower() for w in _WORD_RE.findall(text) if w.lower() not in STOPWORDS}
