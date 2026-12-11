"""Shared metric and tuning utilities for the research evaluation (no UI code here)."""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


def confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    return {
        "tp": int(((y == 1) & (pred == 1)).sum()), "fp": int(((y == 0) & (pred == 1)).sum()),
        "tn": int(((y == 0) & (pred == 0)).sum()), "fn": int(((y == 1) & (pred == 0)).sum()),
    }


def _div(a: float, b: float) -> float:
    return float(a / b) if b > 0 else float("nan")


def metrics(y, pred) -> dict:
    """Precision, recall, F1, false-positive rate. Undefined values are NaN (never faked)."""
    c = confusion(y, pred)
    p = _div(c["tp"], c["tp"] + c["fp"])
    r = _div(c["tp"], c["tp"] + c["fn"])
    f1 = _div(2 * p * r, p + r) if not (np.isnan(p) or np.isnan(r)) else float("nan")
    if c["tp"] == 0 and (c["fp"] + c["fn"]) > 0 and not np.isnan(r):
        f1 = 0.0
    fpr = _div(c["fp"], c["fp"] + c["tn"])
    return {**c, "precision": p, "recall": r, "f1": f1, "fpr": fpr, "n": len(y)}


def fused(E, C, S, w) -> np.ndarray:
    """P = Σ w_i x_i over *available* (non-NaN) signals, weights re-normalised per pair."""
    X = np.vstack([E, C, S]).astype(float)
    W = np.asarray(w, dtype=float).reshape(3, 1)
    avail = ~np.isnan(X)
    num = np.where(avail, X, 0.0) * W
    den = (avail * W).sum(axis=0)
    return np.where(den > 0, num.sum(axis=0) / np.where(den > 0, den, 1.0), 0.0)


def _key(m: dict):
    f1 = -1.0 if np.isnan(m["f1"]) else m["f1"]
    fpr = 1.0 if np.isnan(m["fpr"]) else m["fpr"]
    return (f1, -fpr)


def tune_threshold(y, scores) -> tuple[float, dict]:
    """Choose the threshold maximising F1 (ties: lower FPR, then the larger threshold)."""
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    uniq = np.unique(scores)
    cands = [0.0] + [(a + b) / 2 for a, b in zip(uniq[:-1], uniq[1:])] + [float(uniq[-1]) if len(uniq) else 0.5]
    best_t, best_m = 0.5, None
    for t in cands:
        m = metrics(y, scores >= t)
        if best_m is None or _key(m) >= _key(best_m):
            best_t, best_m = float(t), m
    return best_t, best_m or metrics(y, scores >= 0.5)


@dataclass
class Tuned:
    weights: tuple[float, float, float]
    threshold: float
    val_metrics: dict


def weight_grid(active: tuple[bool, bool, bool], step: float = 0.1):
    n = int(round(1 / step))
    idx = [i for i, a in enumerate(active) if a]
    for combo in itertools.product(range(n + 1), repeat=len(idx)):
        if sum(combo) != n:
            continue
        w = [0.0, 0.0, 0.0]
        for i, c in zip(idx, combo):
            w[i] = c / n
        yield tuple(w)


def tune_hybrid(y, E, C, S, active=(True, True, True), step: float = 0.1) -> Tuned:
    """Grid-search weights (simplex over the active signals) and threshold on VALIDATION data."""
    best: Tuned | None = None
    best_key = None
    for w in weight_grid(active, step):
        scores = fused(E, C, S, w)
        t, m = tune_threshold(y, scores)
        # Ties on (F1, FPR) are broken in favour of more balanced weights (smaller Σw²), which
        # avoids degenerate one-signal solutions that merely tie on small validation sets.
        key = _key(m) + (-sum(x * x for x in w),)
        if best_key is None or key > best_key:
            best, best_key = Tuned(w, t, m), key
    assert best is not None
    return best


def apply_hybrid(E, C, S, tuned: Tuned) -> np.ndarray:
    return fused(E, C, S, tuned.weights) >= tuned.threshold
