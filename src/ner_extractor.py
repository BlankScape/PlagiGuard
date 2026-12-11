"""Named Entity Recognition using spaCy (with a clearly labelled regex fallback).

Entity types extracted: PERSON, ORG, GPE, LOC, DATE, PRODUCT, plus a heuristic
TECH type for technical terms (acronyms such as "NLP", model names such as
"ResNet-50" / "RoBERTa") that general-purpose NER models often miss.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from .config import SPACY_MODEL_PREFERENCE
from .preprocessing import Sentence, normalize_whitespace, strip_citation_markers

SPACY_LABELS = {"PERSON", "ORG", "GPE", "LOC", "DATE", "PRODUCT"}
ENTITY_TYPES = ("PERSON", "ORG", "GPE", "LOC", "DATE", "PRODUCT", "TECH")


class ModelUnavailableError(RuntimeError):
    """Raised when a required model cannot be loaded and no fallback is permitted."""


@dataclass
class NERBackend:
    name: str                 # e.g. "spaCy en_core_web_sm" or "regex fallback"
    is_fallback: bool
    message: str = ""
    nlp: object = field(default=None, repr=False)


@dataclass
class Entity:
    text: str
    key: str          # normalised matching key
    label: str
    sent_idx: int
    context: str      # the sentence the entity appears in
    is_date: bool = False


_TITLE_RE = re.compile(r"^(dr|prof|mr|mrs|ms|sir)\.?\s+", re.I)
_ORG_SUFFIX_RE = re.compile(r"\b(inc|ltd|llc|corp|corporation|co|gmbh|plc)\.?$", re.I)
_YEAR_RE = re.compile(r"\b(?:1[5-9]|20)\d{2}\b")

_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,7}s?\b")
_CAMEL_RE = re.compile(r"\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b|\b[a-z]+[A-Z][A-Za-z0-9]+\b")
_MODEL_NAME_RE = re.compile(r"\b[A-Za-z][A-Za-z]*(?:-[A-Za-z0-9]+)*-\d[\w.]*\b|\b[A-Za-z]+-[A-Za-z]*\d[\w\-]*\b")
_ACRONYM_STOP = {
    "THE", "AND", "FOR", "ARE", "NOT", "BUT", "ALL", "ABSTRACT", "INTRODUCTION", "CONCLUSION",
    "REFERENCES", "FIG", "TABLE", "IEEE", "ACM", "PDF", "DOI", "URL", "HTTP", "HTTPS", "WWW",
    "II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "ET", "AL",
}


def normalize_key(text: str, label: str) -> str:
    """Normalise capitalisation, whitespace, punctuation and type-specific variants."""
    t = unicodedata.normalize("NFKC", text)
    t = normalize_whitespace(t).strip(" ,.;:()[]\"'")
    t = re.sub(r"(?:'s|’s)$", "", t)
    t = re.sub(r"^the\s+", "", t, flags=re.I)
    t = re.sub(r"\s+et\s+al\.?$", "", t, flags=re.I)
    low = t.lower()
    if label == "DATE":
        years = _YEAR_RE.findall(low)
        return years[0] if years else low
    if label == "PERSON":
        low = _TITLE_RE.sub("", low).strip()
        parts = [p for p in re.split(r"[\s.]+", low) if p]
        return parts[-1] if parts else low      # surname-level matching ("J. Smith" == "John Smith")
    if label == "ORG":
        low = _ORG_SUFFIX_RE.sub("", low).strip(" ,.")
        return low
    if label == "TECH":
        return re.sub(r"[\s_\-]+", "", low)
    return low


def load_ner_backend(allow_fallback: bool = False, preference=SPACY_MODEL_PREFERENCE) -> NERBackend:
    """Load the best available spaCy pipeline.

    Raises ModelUnavailableError if no model is installed and ``allow_fallback`` is False.
    With ``allow_fallback`` a regex-only extractor is returned and labelled as a fallback.
    """
    try:
        import spacy
    except ImportError as exc:
        if allow_fallback:
            return NERBackend("regex fallback (spaCy not installed)", True,
                              "spaCy is not installed; using a capitalised-phrase heuristic.")
        raise ModelUnavailableError("spaCy is not installed. Run: pip install spacy") from exc

    errors = []
    for name in preference:
        try:
            nlp = spacy.load(name)
            return NERBackend(f"spaCy {name}", False, f"Loaded {name} (v{nlp.meta.get('version', '?')}).", nlp)
        except Exception as exc:  # missing model, missing spacy-transformers, ...
            errors.append(f"{name}: {type(exc).__name__}")
    msg = (
        "No spaCy English model is installed (tried: " + ", ".join(errors) + "). "
        "Install one with:  python -m spacy download en_core_web_sm"
    )
    if allow_fallback:
        return NERBackend("regex fallback (no spaCy model)", True,
                          "FALLBACK ACTIVE: " + msg + " Using a capitalised-phrase heuristic.")
    raise ModelUnavailableError(msg)


# --- extraction ---------------------------------------------------------------
_CAP_PHRASE_RE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+(?:of|de|van|von|and)\s+)?(?:\s+[A-Z][a-z]+)+)\b")
_YEAR_ONLY_RE = re.compile(r"\b(?:1[89]|20)\d{2}\b")


def _tech_terms(sentence: str) -> list[tuple[int, int, str]]:
    spans = []
    for rx in (_MODEL_NAME_RE, _CAMEL_RE, _ACRONYM_RE):
        for m in rx.finditer(sentence):
            term = m.group(0)
            if rx is _ACRONYM_RE and (term.upper() in _ACRONYM_STOP or len(term.rstrip("s")) < 2):
                continue
            if term.isdigit() or not any(ch.isupper() for ch in term):
                continue  # e.g. "top-5", "3x3": not a technical name
            spans.append((m.start(), m.end(), term))
    return spans


def _overlaps(a: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    return any(a[0] < e and s < a[1] for s, e in spans)


def _valid(text: str, label: str) -> bool:
    t = text.strip()
    if len(t) < 2 or not re.search(r"[A-Za-z0-9]", t):
        return False
    if label != "DATE" and t.isdigit():
        return False
    if label == "DATE" and not _YEAR_RE.search(t) and not re.search(r"[A-Za-z]{3,}", t):
        return False
    return True


def extract_entities(sentences: list[Sentence], backend: NERBackend) -> list[Entity]:
    """Extract entities from body-text sentences (reference lists are excluded upstream)."""
    clean = [strip_citation_markers(s.text) for s in sentences]
    entities: list[Entity] = []

    if backend.nlp is not None:
        nlp = backend.nlp
        disable = [p for p in ("parser", "lemmatizer", "senter") if p in nlp.pipe_names]
        docs = nlp.pipe(clean, batch_size=64, disable=disable)
        for idx, (doc, sent) in enumerate(zip(docs, clean)):
            taken: list[tuple[int, int]] = []
            for ent in doc.ents:
                if ent.label_ not in SPACY_LABELS or not _valid(ent.text, ent.label_):
                    continue
                key = normalize_key(ent.text, ent.label_)
                if not key:
                    continue
                taken.append((ent.start_char, ent.end_char))
                entities.append(Entity(ent.text.strip(), key, ent.label_, idx, sent,
                                       ent.label_ == "DATE"))
            for s, e, term in _tech_terms(sent):
                if _overlaps((s, e), taken):
                    continue
                key = normalize_key(term, "TECH")
                if key:
                    taken.append((s, e))
                    entities.append(Entity(term, key, "TECH", idx, sent))
    else:  # regex fallback (clearly labelled by the backend)
        for idx, sent in enumerate(clean):
            taken: list[tuple[int, int]] = []
            for m in _CAP_PHRASE_RE.finditer(sent):
                if m.start() == 0 and len(m.group(0).split()) < 2:
                    continue
                taken.append((m.start(), m.end()))
                entities.append(Entity(m.group(0), normalize_key(m.group(0), "ORG"), "ORG", idx, sent))
            for m in _YEAR_ONLY_RE.finditer(sent):
                entities.append(Entity(m.group(0), m.group(0), "DATE", idx, sent, True))
            for s, e, term in _tech_terms(sent):
                if not _overlaps((s, e), taken):
                    entities.append(Entity(term, normalize_key(term, "TECH"), "TECH", idx, sent))
    return entities
