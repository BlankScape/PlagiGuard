"""Entity matching between two documents and the entity similarity score (E).

Design goals (so that "every shared entity" is NOT treated as evidence):
  1. Entity types carry different weights (a shared PERSON/ORG/technical term is
     more informative than a shared DATE or a country).
  2. A short stop-list of ubiquitous academic entities is ignored.
  3. Additive smoothing penalises overlap that rests on very few entities.
  4. Each shared entity is checked for *contextual support*: the sentences in
     which it occurs in the two documents must also share content words.
     Shared entities appearing in unrelated contexts reduce the score.

    J      = Σ_w(shared) / (Σ_w(union) + smoothing)            weighted Jaccard
    Cont_A = Σ_w(shared) / (Σ_w(entities of A) + smoothing)    containment of A in B
    E      = (0.5·J + 0.5·Cont_A) · (0.5 + 0.5·support_ratio)

support_ratio = weight share of shared entities whose best context pair has a
content-word Jaccard ≥ ``support_threshold``.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .ner_extractor import Entity
from .preprocessing import content_tokens

TYPE_WEIGHTS = {
    "PERSON": 1.0, "ORG": 1.0, "TECH": 1.0, "PRODUCT": 1.0,
    "GPE": 0.6, "LOC": 0.6, "DATE": 0.3,
}
GENERIC_ENTITIES = {
    "ieee", "acm", "arxiv", "springer", "elsevier", "wiley", "doi", "fig", "figure", "table",
    "eq", "et al", "pdf", "url", "http", "https", "www", "nips", "neurips", "icml", "iclr",
    "cvpr", "emnlp", "acl", "naacl", "aaai", "ijcai", "proc", "etc", "world", "internet",
}
_MAX_CONTEXTS = 12


@dataclass
class EntityMatch:
    key: str
    label: str
    text_a: str
    text_b: str
    count_a: int
    count_b: int
    weight: float
    context_a: str
    context_b: str
    context_overlap: float
    supported: bool


@dataclass
class EntityResult:
    score: float = 0.0
    weighted_jaccard: float = 0.0
    containment_a: float = 0.0
    support_ratio: float = 0.0
    n_unique_a: int = 0
    n_unique_b: int = 0
    n_mentions_a: int = 0
    n_mentions_b: int = 0
    n_common: int = 0
    available: bool = True
    note: str = ""
    matches: list[EntityMatch] = field(default_factory=list)
    type_counts_a: dict = field(default_factory=dict)
    type_counts_b: dict = field(default_factory=dict)
    type_counts_common: dict = field(default_factory=dict)


def _group(entities: list[Entity]) -> dict[tuple[bool, str], list[Entity]]:
    groups: dict[tuple[bool, str], list[Entity]] = defaultdict(list)
    for e in entities:
        if e.key in GENERIC_ENTITIES or len(e.key) < 2:
            continue
        groups[(e.is_date, e.key)].append(e)
    return groups


def _weight(ents: list[Entity]) -> float:
    return max(TYPE_WEIGHTS.get(e.label, 0.5) for e in ents)


def _majority_label(ents: list[Entity]) -> str:
    counts: dict[str, int] = defaultdict(int)
    for e in ents:
        counts[e.label] += 1
    return max(counts, key=counts.get)


def _context_overlap(ents_a: list[Entity], ents_b: list[Entity]) -> tuple[float, str, str]:
    """Best content-word Jaccard between a context of A and a context of B."""
    best, best_a, best_b = 0.0, ents_a[0].context, ents_b[0].context
    seen_a: set[str] = set()
    for ea in ents_a:
        if ea.context in seen_a or len(seen_a) >= _MAX_CONTEXTS:
            continue
        seen_a.add(ea.context)
        ta = content_tokens(ea.context) - set(ea.key.split())
        seen_b: set[str] = set()
        for eb in ents_b:
            if eb.context in seen_b or len(seen_b) >= _MAX_CONTEXTS:
                continue
            seen_b.add(eb.context)
            tb = content_tokens(eb.context) - set(eb.key.split())
            if not ta or not tb:
                continue
            j = len(ta & tb) / len(ta | tb)
            if j > best:
                best, best_a, best_b = j, ea.context, eb.context
    return best, best_a, best_b


def match_entities(
    ents_a: list[Entity],
    ents_b: list[Entity],
    smoothing: float = 1.0,
    support_threshold: float = 0.15,
) -> EntityResult:
    res = EntityResult(n_mentions_a=len(ents_a), n_mentions_b=len(ents_b))
    ga, gb = _group(ents_a), _group(ents_b)
    res.n_unique_a, res.n_unique_b = len(ga), len(gb)

    def counts(groups) -> dict:
        out: dict[str, int] = defaultdict(int)
        for ents in groups.values():
            out[_majority_label(ents)] += 1
        return dict(out)

    res.type_counts_a, res.type_counts_b = counts(ga), counts(gb)

    if not ga or not gb:
        res.available = False
        res.note = "No entities were extracted from one of the documents; entity score is unavailable."
        return res

    common_keys = set(ga) & set(gb)
    weight_a = sum(_weight(v) for v in ga.values())
    weight_b = sum(_weight(v) for v in gb.values())
    weight_common = 0.0
    weight_supported = 0.0
    common_types: dict[str, int] = defaultdict(int)

    for k in common_keys:
        ea, eb = ga[k], gb[k]
        w = max(_weight(ea), _weight(eb))
        weight_common += w
        overlap, ctx_a, ctx_b = _context_overlap(ea, eb)
        supported = overlap >= support_threshold
        if supported:
            weight_supported += w
        label = _majority_label(ea)
        common_types[label] += 1
        res.matches.append(
            EntityMatch(k[1], label, ea[0].text, eb[0].text, len(ea), len(eb), w,
                        ctx_a, ctx_b, round(overlap, 3), supported)
        )
    res.n_common = len(common_keys)
    res.type_counts_common = dict(common_types)
    res.matches.sort(key=lambda m: (-m.weight * (1 if m.supported else 0.5), -m.context_overlap, m.key))

    union_w = weight_a + weight_b - weight_common
    res.weighted_jaccard = weight_common / (union_w + smoothing)
    res.containment_a = weight_common / (weight_a + smoothing)
    res.support_ratio = (weight_supported / weight_common) if weight_common > 0 else 0.0
    base = 0.5 * res.weighted_jaccard + 0.5 * res.containment_a
    res.score = max(0.0, min(1.0, base * (0.5 + 0.5 * res.support_ratio)))
    return res
