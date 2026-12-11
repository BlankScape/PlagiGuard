"""Hybrid score fusion:  P = wE·E + wC·C + wS·S  (weights non-negative, sum to 1).

Component scores E, C, S are each on a 0-1 scale. P is a *similarity indicator*; it is not
a calibrated probability and never a confirmed finding of plagiarism.
Default weights/threshold are untuned; tune them on labelled validation data
(experiments/evaluate.py) before drawing research conclusions.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def normalize_weights(w_e: float, w_c: float, w_s: float) -> tuple[float, float, float]:
    """Scale non-negative weights so they sum to 1."""
    ws = (float(w_e), float(w_c), float(w_s))
    if any(w < 0 for w in ws):
        raise ValueError("Weights must be non-negative.")
    total = sum(ws)
    if total <= 0:
        raise ValueError("At least one weight must be greater than zero.")
    return tuple(w / total for w in ws)  # type: ignore[return-value]


@dataclass
class FusionResult:
    score: float
    weights_requested: tuple[float, float, float]
    weights_used: tuple[float, float, float]
    components: dict                      # name -> score or None
    contributions: dict                   # name -> weighted contribution to P
    unavailable: list[str] = field(default_factory=list)
    threshold: float = 0.5
    category: str = ""
    flagged: bool = False
    explanation: str = ""


def categorize(p: float, threshold: float) -> str:
    if p >= threshold:
        return "High similarity indicator - human review required"
    if p >= 0.6 * threshold:
        return "Moderate similarity indicator - review suggested"
    return "Low similarity indicator"


def fuse(
    e: float | None,
    c: float | None,
    s: float | None,
    weights: tuple[float, float, float] = (0.3, 0.3, 0.4),
    threshold: float = 0.5,
    renormalize_missing: bool = True,
) -> FusionResult:
    req = normalize_weights(*weights)
    names = ("Entity (E)", "Citation (C)", "Semantic (S)")
    vals = (e, c, s)
    unavailable = [n for n, v in zip(names, vals) if v is None]
    for v in vals:
        if v is not None and not (0.0 <= v <= 1.0 + 1e-9):
            raise ValueError("Component scores must lie in [0, 1].")

    used = list(req)
    if unavailable and renormalize_missing:
        avail_total = sum(w for w, v in zip(req, vals) if v is not None)
        if avail_total <= 0:
            raise ValueError("Every signal with a non-zero weight is unavailable for these documents.")
        used = [w / avail_total if v is not None else 0.0 for w, v in zip(req, vals)]

    contrib = {n: (u * v if v is not None else 0.0) for n, u, v in zip(names, used, vals)}
    p = max(0.0, min(1.0, sum(contrib.values())))

    terms = []
    for n, u, v in zip(names, used, vals):
        short = n.split("(")[1][0]
        terms.append(f"{u:.2f}×{short}[{'n/a' if v is None else format(v, '.3f')}]")
    expl = "P = " + " + ".join(terms) + f" = {p:.3f}"
    if unavailable:
        expl += ("  | unavailable signal(s): " + ", ".join(unavailable) +
                 ("; remaining weights were re-normalised." if renormalize_missing
                  else "; unavailable signals were counted as 0."))
    return FusionResult(
        score=p, weights_requested=req, weights_used=tuple(used),  # type: ignore[arg-type]
        components=dict(zip(names, vals)), contributions=contrib, unavailable=unavailable,
        threshold=threshold, category=categorize(p, threshold), flagged=p >= threshold,
        explanation=expl,
    )
