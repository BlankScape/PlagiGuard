"""Citation pattern matching: LCCS-style sequence matching, Greedy Citation Tiling and
CPA-inspired proximity analysis.

Source identity
---------------
Two citations are the same source only when their alias sets are linked (DOI, normalised
title, or first-author+year). A union-find over all aliases of both documents assigns a
canonical source id. Citation *numbers* are never compared across documents unless
neither document has a reference entry for them ("heuristic" evidence, weight 0.4).

Match strength -> weight:  strong (shared DOI/title) 1.0 | metadata (author+year) 0.8 |
heuristic (bare number) 0.4.

Algorithms
----------
* LCCS  - Longest Common Citation Sequence (Gipp & Beel): the longest sequence of
  shared sources occurring in the same order in both documents (gaps allowed), computed
  by dynamic programming and weighted by match strength. Score = weightedLCCS / min(|A|,|B|).
* GCT   - Greedy Citation Tiling: repeatedly take the longest *contiguous* run of shared
  sources (>= 2) not yet tiled. Score = tiled weight / min(|A|,|B|).
* CPA   - Citation Proximity Analysis-inspired: every pair of distinct sources cited close
  together gets a proximity weight (same sentence 1.0, same paragraph 0.5, adjacent
  paragraph 0.25). Score = Σ min(wA,wB)·strength over shared pairs / min(ΣwA, ΣwB).
  This is an *inspired* simplification: Gipp's original CPA also uses document-structure
  levels such as sections.
* Source overlap - shared distinct sources / min(#sources). Weak on its own because
  related papers legitimately cite the same literature.

C = weighted average of the *available* components with nominal weights
    LCCS 0.35, CPA 0.35, GCT 0.20, overlap 0.10.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .citation_extractor import Citation, CitationData

STRENGTH_WEIGHT = {"strong": 1.0, "metadata": 0.8, "heuristic": 0.4}
COMPONENT_WEIGHTS = {"lccs": 0.35, "cpa": 0.35, "gct": 0.20, "overlap": 0.10}
MAX_SEQ = 1500


@dataclass
class SharedSource:
    display_a: str
    display_b: str
    basis: str            # strong | metadata | heuristic
    count_a: int
    count_b: int


@dataclass
class CitationMatchResult:
    score: float = 0.0
    available: bool = False
    note: str = ""
    n_citations_a: int = 0
    n_citations_b: int = 0
    n_sources_a: int = 0
    n_sources_b: int = 0
    n_shared_sources: int = 0
    lccs_len: int = 0
    lccs_weighted: float = 0.0
    lccs_score: float | None = None
    gct_score: float | None = None
    cpa_score: float | None = None
    overlap_score: float | None = None
    heuristic_only: bool = False
    shared_sources: list[SharedSource] = field(default_factory=list)
    lccs_pairs: list[tuple[str, str, str]] = field(default_factory=list)   # (pos, A label, B label)
    tiles: list[dict] = field(default_factory=list)
    cpa_pairs: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    positions_a: list[tuple[int, bool]] = field(default_factory=list)       # (rank, shared?)
    positions_b: list[tuple[int, bool]] = field(default_factory=list)

    @property
    def n_patterns(self) -> int:
        """Detected matching citation patterns: LCCS run + tiles + shared proximity pairs."""
        return (1 if self.lccs_len >= 2 else 0) + len(self.tiles) + len(self.cpa_pairs)


class _UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _aliases_kind(aliases) -> set[str]:
    return {a.split(":", 1)[0] for a in aliases}


def _collapse(seq: list[tuple[str, Citation]]) -> list[tuple[str, Citation]]:
    out = []
    for item in seq:
        if not out or out[-1][0] != item[0]:
            out.append(item)
    return out


def _weighted_lccs(a: list[str], b: list[str], w: dict[str, float]):
    n, m = len(a), len(b)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        ai = a[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                row[j] = prev[j - 1] + w.get(ai, 0.0)
            else:
                row[j] = prev[j] if prev[j] >= row[j - 1] else row[j - 1]
    # backtrack
    i, j, pairs = n, m, []
    while i > 0 and j > 0:
        if a[i - 1] == b[j - 1] and abs(dp[i][j] - (dp[i - 1][j - 1] + w.get(a[i - 1], 0.0))) < 1e-9 \
                and w.get(a[i - 1], 0.0) > 0:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return dp[n][m], pairs


def _greedy_tiling(a: list[str], b: list[str], shared: set[str], min_len: int = 2):
    used_a, used_b = [False] * len(a), [False] * len(b)
    tiles = []
    while True:
        best = (0, -1, -1)
        for i in range(len(a)):
            if used_a[i] or a[i] not in shared:
                continue
            for j in range(len(b)):
                if used_b[j] or a[i] != b[j]:
                    continue
                k = 0
                while (i + k < len(a) and j + k < len(b) and not used_a[i + k] and not used_b[j + k]
                       and a[i + k] == b[j + k] and a[i + k] in shared):
                    k += 1
                if k > best[0]:
                    best = (k, i, j)
        if best[0] < min_len:
            break
        k, i, j = best
        for t in range(k):
            used_a[i + t] = used_b[j + t] = True
        tiles.append({"start_a": i, "start_b": j, "length": k, "ids": a[i : i + k]})
    return tiles


def _proximity_pairs(seq: list[tuple[str, Citation]]) -> dict[frozenset, float]:
    pairs: dict[frozenset, float] = {}
    n = len(seq)
    for i in range(n):
        ci = seq[i][1]
        for j in range(i + 1, n):
            cj = seq[j][1]
            if cj.para_idx - ci.para_idx > 1:
                break
            if seq[i][0] == seq[j][0]:
                continue
            if cj.sent_idx == ci.sent_idx:
                w = 1.0
            elif cj.para_idx == ci.para_idx:
                w = 0.5
            else:
                w = 0.25
            key = frozenset((seq[i][0], seq[j][0]))
            if w > pairs.get(key, 0.0):
                pairs[key] = w
    return pairs


def match_citations(cit_a: CitationData, cit_b: CitationData) -> CitationMatchResult:
    res = CitationMatchResult(n_citations_a=len(cit_a.citations), n_citations_b=len(cit_b.citations))
    res.warnings = [f"Doc A: {w}" for w in cit_a.warnings] + [f"Doc B: {w}" for w in cit_b.warnings]
    if not cit_a.citations or not cit_b.citations:
        side = "both documents" if not cit_a.citations and not cit_b.citations else (
            "Document A" if not cit_a.citations else "Document B")
        res.note = f"No citations were detected in {side}; citation score is unavailable (not zero)."
        return res
    res.available = True

    # --- canonical source ids --------------------------------------------------
    uf = _UnionFind()
    for cits in (cit_a.citations, cit_b.citations):
        for c in cits:
            al = sorted(c.aliases)
            for x in al[1:]:
                uf.union(al[0], x)
            uf.find(al[0])
    ids_a = [(uf.find(sorted(c.aliases)[0]), c) for c in cit_a.citations][:MAX_SEQ]
    ids_b = [(uf.find(sorted(c.aliases)[0]), c) for c in cit_b.citations][:MAX_SEQ]
    if len(cit_a.citations) > MAX_SEQ or len(cit_b.citations) > MAX_SEQ:
        res.warnings.append(f"Only the first {MAX_SEQ} citations per document were analysed.")

    aliases_a: dict[str, set] = {}
    aliases_b: dict[str, set] = {}
    disp_a: dict[str, str] = {}
    disp_b: dict[str, str] = {}
    cnt_a: dict[str, int] = {}
    cnt_b: dict[str, int] = {}
    for rid, c in ids_a:
        aliases_a.setdefault(rid, set()).update(c.aliases)
        disp_a.setdefault(rid, c.display)
        cnt_a[rid] = cnt_a.get(rid, 0) + 1
    for rid, c in ids_b:
        aliases_b.setdefault(rid, set()).update(c.aliases)
        disp_b.setdefault(rid, c.display)
        cnt_b[rid] = cnt_b.get(rid, 0) + 1
    res.n_sources_a, res.n_sources_b = len(aliases_a), len(aliases_b)

    shared_ids = set(aliases_a) & set(aliases_b)
    strength: dict[str, str] = {}
    for rid in shared_ids:
        common = aliases_a[rid] & aliases_b[rid]
        kinds = _aliases_kind(common)
        if kinds & {"doi", "title"}:
            strength[rid] = "strong"
        elif "meta" in kinds:
            strength[rid] = "metadata"
        elif kinds == {"num"} or (not kinds):
            strength[rid] = "heuristic"
        else:
            strength[rid] = "metadata"
    weight = {rid: STRENGTH_WEIGHT[s] for rid, s in strength.items()}
    res.n_shared_sources = len(shared_ids)
    res.heuristic_only = bool(shared_ids) and all(s == "heuristic" for s in strength.values())
    for rid in sorted(shared_ids, key=lambda r: (-weight[r], disp_a[r])):
        res.shared_sources.append(
            SharedSource(disp_a[rid], disp_b[rid], strength[rid], cnt_a[rid], cnt_b[rid]))
    if res.heuristic_only:
        res.warnings.append(
            "Only HEURISTIC citation matches (bare citation numbers without reference entries) were "
            "found. Numbers from two different documents do not necessarily denote the same source."
        )

    # --- sequences -------------------------------------------------------------
    seq_a, seq_b = _collapse(ids_a), _collapse(ids_b)
    a_ids, b_ids = [x for x, _ in seq_a], [x for x, _ in seq_b]
    res.positions_a = [(i, rid in shared_ids) for i, (rid, _) in enumerate(seq_a)]
    res.positions_b = [(i, rid in shared_ids) for i, (rid, _) in enumerate(seq_b)]
    denom = max(1, min(len(a_ids), len(b_ids)))

    components: dict[str, float] = {}

    # LCCS
    lw, pairs = _weighted_lccs(a_ids, b_ids, weight)
    res.lccs_len = len(pairs)
    res.lccs_weighted = lw
    res.lccs_score = min(1.0, lw / denom)
    components["lccs"] = res.lccs_score
    for k, (i, j) in enumerate(pairs, 1):
        res.lccs_pairs.append((str(k), seq_a[i][1].display, seq_b[j][1].display))

    # GCT
    if min(len(a_ids), len(b_ids)) >= 2:
        tiles = _greedy_tiling(a_ids, b_ids, shared_ids)
        tiled = sum(sum(weight[x] for x in t["ids"]) for t in tiles)
        res.gct_score = min(1.0, tiled / denom)
        components["gct"] = res.gct_score
        for t in tiles:
            res.tiles.append({
                "length": t["length"],
                "sources": [disp_a[x] for x in t["ids"]],
                "pos_a": t["start_a"] + 1, "pos_b": t["start_b"] + 1,
            })

    # CPA-inspired proximity
    prox_a, prox_b = _proximity_pairs(seq_a), _proximity_pairs(seq_b)
    tot_a, tot_b = sum(prox_a.values()), sum(prox_b.values())
    if tot_a > 0 and tot_b > 0:
        shared_w = 0.0
        for key in set(prox_a) & set(prox_b):
            x, y = tuple(key)
            if x in shared_ids and y in shared_ids:
                s = min(weight[x], weight[y])
                wmin = min(prox_a[key], prox_b[key])
                shared_w += wmin * s
                res.cpa_pairs.append({
                    "source_1": disp_a[x], "source_2": disp_a[y],
                    "proximity_a": prox_a[key], "proximity_b": prox_b[key], "weight": round(wmin * s, 3),
                })
        res.cpa_score = min(1.0, shared_w / min(tot_a, tot_b))
        components["cpa"] = res.cpa_score
        res.cpa_pairs.sort(key=lambda d: -d["weight"])

    # source overlap
    res.overlap_score = min(1.0, sum(weight.values()) / max(1, min(res.n_sources_a, res.n_sources_b)))
    components["overlap"] = res.overlap_score

    wsum = sum(COMPONENT_WEIGHTS[k] for k in components)
    res.score = sum(COMPONENT_WEIGHTS[k] * v for k, v in components.items()) / wsum
    missing = [k for k in COMPONENT_WEIGHTS if k not in components]
    if missing:
        res.note = ("Components not computable for these documents (too few citations / no "
                    f"co-citation pairs): {', '.join(missing)}; the remaining components were re-weighted.")
    return res
