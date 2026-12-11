"""Citation and reference-list extraction.

Detects
  * numeric in-text citations: [1], [1, 3], [2-5]
  * author-year citations: (Smith, 2020), (Smith and Jones, 2019; Lee et al., 2021),
    narrative "Smith et al. (2020)"
  * DOIs and reference-list entries (numbered, bracketed, APA-style)

Each citation carries a set of *aliases* (``doi:...``, ``title:...``, ``meta:surname|year``,
``num:N``). Two citations from different documents refer to the same source only if
their alias sets intersect - citation numbers from two unrelated documents are NEVER
assumed to be the same source. ``num:N`` aliases (unresolved numeric citations) are
heuristic and are flagged as such downstream.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field

from .preprocessing import NUM_CITATION_RE, Sentence, normalize_whitespace

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>\]\)]+)", re.I)
_YEAR = r"(?:19|20)\d{2}[a-z]?"
_NAME = r"[A-Z][A-Za-z'’\-]+"
_AUTHORS = rf"{_NAME}(?:\s+(?:and|&)\s+{_NAME}|\s+et\s+al\.?)?"

PAREN_RE = re.compile(r"\(([^()]{3,300})\)")
PAREN_PART_RE = re.compile(
    rf"^\s*(?:e\.g\.,?\s*|see\s+|cf\.\s*|also\s+)?({_AUTHORS})[,\s]+({_YEAR})"
)
NARRATIVE_RE = re.compile(rf"\b({_AUTHORS})\s*\(\s*({_YEAR})(?:\s*[,;]\s*{_YEAR})*\s*\)")
_STOP_NAMES = {"Figure", "Fig", "Table", "Section", "Eq", "Equation", "In", "See", "Since", "During", "From"}


@dataclass
class ReferenceEntry:
    raw: str
    number: int | None
    doi: str | None
    year: str | None
    first_author: str | None
    title: str | None
    aliases: frozenset
    display: str


@dataclass
class Citation:
    raw: str
    kind: str                  # "numeric" | "author_year"
    position: int              # char offset in body
    sent_idx: int
    para_idx: int
    aliases: frozenset
    resolved: bool             # True if tied to a reference entry / author+year
    display: str
    ref_number: int | None = None


@dataclass
class CitationData:
    citations: list[Citation] = field(default_factory=list)
    references: list[ReferenceEntry] = field(default_factory=list)
    has_reference_list: bool = False
    unresolved: int = 0
    dois: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def n_markers(self) -> int:
        return len(self.citations)


# --- reference list parsing ------------------------------------------------------
_BRACKET_START = re.compile(r"^\s*\[\s*(\d{1,3})\s*\]\s*")
_NUMBER_START = re.compile(r"^\s*(\d{1,3})[.)]\s+(?=\S)")
_AUTHOR_START = re.compile(rf"^\s*(?:{_NAME}),\s+(?:[A-Z]\.|[A-Z][a-z]+)|^\s*(?:[A-Z]\.\s?){{1,3}}\s*{_NAME}")


def _split_reference_entries(ref_text: str) -> list[tuple[int | None, str]]:
    entries: list[tuple[int | None, list[str]]] = []
    for line in ref_text.split("\n"):
        if not line.strip():
            entries.append((None, []))  # blank line separator marker
            continue
        m = _BRACKET_START.match(line) or _NUMBER_START.match(line)
        if m:
            entries.append((int(m.group(1)), [line[m.end():].strip()]))
            continue
        starts_new = bool(_AUTHOR_START.match(line)) and entries and entries[-1][1] and \
            re.search(rf"\b{_YEAR}\b|10\.\d{{4,9}}/", " ".join(entries[-1][1]))
        if not entries or entries[-1][1] == [] or starts_new:
            if entries and entries[-1][1] == [] and entries[-1][0] is None:
                entries[-1] = (None, [line.strip()])
            else:
                entries.append((None, [line.strip()]))
        else:
            entries[-1][1].append(line.strip())
    out = []
    for num, lines in entries:
        txt = normalize_whitespace(" ".join(lines))
        if len(txt) >= 15:
            out.append((num, txt))
    return out


def _first_author(text: str) -> str | None:
    t = re.sub(r"^\s*\[?\d{1,3}[\].)]?\s*", "", text)
    m = re.match(rf"^({_NAME}),\s+(?:[A-Z]\.|[A-Z][a-z]+)", t)          # APA: Smith, J.
    if m:
        return m.group(1)
    m = re.match(rf"^(?:[A-Z]\.[\s\-]?){{1,3}}\s*({_NAME})", t)          # IEEE: J. K. Smith
    if m:
        return m.group(1)
    m = re.match(rf"^[A-Z][a-z]+\s+(?:[A-Z]\.\s+)?({_NAME})", t)         # John Smith
    if m:
        return m.group(1)
    return None


def _title(text: str) -> str | None:
    m = re.search(r"[\"“]([^\"”]{8,250})[\"”]", text)
    if m:
        return m.group(1).strip(" ,.")
    m = re.search(rf"\(\s*{_YEAR}\s*\)\.?\s*([^.]{{8,250}})\.", text)       # APA
    if m:
        return m.group(1).strip()
    parts = [p.strip() for p in re.split(r"\.\s+", text) if len(p.strip()) > 8]
    if len(parts) >= 2:
        return parts[1]
    return None


def _norm_title(title: str | None) -> str | None:
    if not title:
        return None
    words = re.findall(r"[a-z0-9]+", title.lower())
    return " ".join(words[:8]) if len(words) >= 4 else None


def _make_aliases(doi, year, author, title) -> frozenset:
    al = set()
    if doi:
        al.add("doi:" + doi.lower())
    nt = _norm_title(title)
    if nt:
        al.add("title:" + nt)
    if author and year:
        al.add(f"meta:{author.lower()}|{year[:4]}")
    return frozenset(al)


def parse_references(ref_text: str) -> list[ReferenceEntry]:
    refs = []
    for number, raw in _split_reference_entries(ref_text):
        dm = DOI_RE.search(raw)
        doi = dm.group(1).rstrip(".,;)") if dm else None
        ym = re.search(rf"\b({_YEAR})\b", raw)
        year = ym.group(1) if ym else None
        author = _first_author(raw)
        title = _title(raw)
        aliases = _make_aliases(doi, year, author, title)
        if not aliases:
            continue
        label = f"{author or 'Unknown'} ({year or 'n.d.'})"
        if title:
            label += f" - {title[:70]}"
        refs.append(ReferenceEntry(raw, number, doi, year, author, title, aliases, label))
    return refs


# --- in-text extraction ------------------------------------------------------------
def _expand_numeric(marker: str) -> list[int]:
    inner = marker.strip("[] ")
    nums: list[int] = []
    for part in re.split(r"[,;]", inner):
        part = part.strip()
        rng = re.split(r"[–—\-]", part)
        try:
            if len(rng) == 2 and rng[0].strip() and rng[1].strip():
                lo, hi = int(rng[0]), int(rng[1])
                if lo <= hi and hi - lo <= 60:
                    nums.extend(range(lo, hi + 1))
                else:  # malformed range - keep endpoints only
                    nums.extend([lo, hi])
            elif part:
                nums.append(int(part))
        except ValueError:
            continue
    return nums


def extract_citations(
    body: str,
    sentences: list[Sentence],
    ref_text: str = "",
) -> CitationData:
    data = CitationData()
    data.references = parse_references(ref_text) if ref_text.strip() else []
    data.has_reference_list = bool(data.references)
    by_number = {r.number: r for r in data.references if r.number is not None}
    by_meta: dict[str, ReferenceEntry] = {}
    for r in data.references:
        for a in r.aliases:
            if a.startswith("meta:"):
                by_meta.setdefault(a, r)

    starts = [s.start for s in sentences]

    def locate(pos: int) -> tuple[int, int]:
        i = max(0, bisect.bisect_right(starts, pos) - 1) if starts else 0
        para = sentences[i].para_idx if sentences else 0
        return i, para

    found: list[Citation] = []

    for m in NUM_CITATION_RE.finditer(body):
        nums = _expand_numeric(m.group(0))
        if not nums:
            data.warnings.append(f"Malformed numeric citation ignored: {m.group(0)!r}")
            continue
        si, pi = locate(m.start())
        for n in nums:
            ref = by_number.get(n)
            if ref:
                found.append(Citation(m.group(0), "numeric", m.start(), si, pi, ref.aliases, True,
                                      ref.display, n))
            else:
                found.append(Citation(m.group(0), "numeric", m.start(), si, pi,
                                      frozenset({f"num:{n}"}), False, f"[{n}]", n))

    def add_author_year(raw: str, authors: str, year: str, pos: int):
        surname = re.match(_NAME, authors.strip()).group(0)
        if surname in _STOP_NAMES:
            return
        alias = f"meta:{surname.lower()}|{year[:4]}"
        si, pi = locate(pos)
        ref = by_meta.get(alias)
        aliases = frozenset({alias}) | (ref.aliases if ref else frozenset())
        disp = ref.display if ref else f"{surname} ({year})"
        found.append(Citation(raw, "author_year", pos, si, pi, aliases, True, disp))

    for pm in PAREN_RE.finditer(body):
        inner = pm.group(1)
        if not re.search(_YEAR, inner):
            continue
        for part in inner.split(";"):
            am = PAREN_PART_RE.match(part)
            if am:
                add_author_year(pm.group(0), am.group(1), am.group(2), pm.start())
    for nm in NARRATIVE_RE.finditer(body):
        add_author_year(nm.group(0), nm.group(1), nm.group(2), nm.start())

    found.sort(key=lambda c: c.position)
    data.citations = found
    data.unresolved = sum(1 for c in found if not c.resolved)
    if data.unresolved:
        if data.has_reference_list:
            data.warnings.append(
                f"{data.unresolved} numeric citation(s) have no matching reference entry; "
                "they can only be matched heuristically by number."
            )
        else:
            data.warnings.append(
                "No reference list was detected; numeric citations can only be matched "
                "heuristically by number (this is weak evidence)."
            )
    data.dois = sorted({r.doi.lower() for r in data.references if r.doi})
    if ref_text.strip() and not data.references:
        data.warnings.append("A reference section was found but no entries could be parsed.")
    return data
