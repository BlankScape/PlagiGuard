"""Research evaluation on labelled document pairs.

    python -m experiments.evaluate --manifest data/eval_demo/manifest.csv --out results

Manifest CSV columns:  pair_id, file_a, file_b, label (1 = B is a copy/paraphrase source of A,
0 = not), [group_id], [split = train|val|test].  Paths are relative to the manifest folder.
If ``split`` is absent, pairs are split 60/20/20 by connected component of shared documents
(seeded), so a document never appears in two splits.

Protocol
  * No leakage: every document must belong to exactly one split (checked; the run aborts otherwise).
  * Weights/thresholds are tuned on the VALIDATION split only; TEST metrics are computed once.
  * The TF-IDF baseline vectoriser is fitted on TRAIN documents only.
  * Systems: TF-IDF cosine | Sentence-BERT | NER + citation | Full hybrid.
  * Everything written to ``results/`` comes from this run. Undefined metrics are left empty/NaN.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import AnalysisSettings
from src.document_parser import parse_document
from src.ner_extractor import ModelUnavailableError, load_ner_backend
from src.pipeline import AnalysisError, analyze
from src.preprocessing import clean_text
from src.semantic_matcher import load_semantic_backend

from .ablation import run_ablation
from .common import apply_hybrid, metrics, tune_hybrid, tune_threshold


def load_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    need = {"pair_id", "file_a", "file_b", "label"}
    if not need <= set(df.columns):
        raise SystemExit(f"Manifest must contain columns {sorted(need)}; found {list(df.columns)}")
    if not set(df["label"].unique()) <= {0, 1}:
        raise SystemExit("label must be 0 or 1")
    return df


def assign_splits(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Split by connected component of shared documents so that no document crosses splits."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(df.file_a, df.file_b):
        parent[find(a)] = find(b)
    if "group_id" in df.columns:
        first: dict[str, str] = {}
        for g, a in zip(df.group_id, df.file_a):
            if g in first:
                parent[find(a)] = find(first[g])
            else:
                first[g] = a
    comp = df.file_a.map(find)
    comps = sorted(comp.unique())
    random.Random(seed).shuffle(comps)
    n = len(comps)
    n_train, n_val = max(1, round(0.6 * n)), max(1, round(0.2 * n))
    mapping = {}
    for i, c in enumerate(comps):
        mapping[c] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    out = df.copy()
    out["split"] = comp.map(mapping)
    return out


def check_leakage(df: pd.DataFrame) -> None:
    doc_split: dict[str, set] = {}
    for _, r in df.iterrows():
        for f in (r.file_a, r.file_b):
            doc_split.setdefault(f, set()).add(r.split)
    leaks = {d: s for d, s in doc_split.items() if len(s) > 1}
    if leaks:
        raise SystemExit(f"DATA LEAKAGE: documents appear in more than one split: {leaks}")
    if "group_id" in df.columns:
        gs: dict[str, set] = {}
        for g, s in zip(df.group_id, df.split):
            gs.setdefault(str(g), set()).add(s)
        bad = {g: s for g, s in gs.items() if len(s) > 1}
        if bad:
            raise SystemExit(f"DATA LEAKAGE: group_id values span several splits: {bad}")


def _nan(x):
    return float("nan") if x is None else float(x)


def compute_features(df: pd.DataFrame, root: Path, settings: AnalysisSettings, ner, sem, log) -> pd.DataFrame:
    cache: dict[str, object] = {}

    def doc(name):
        if name not in cache:
            p = root / name
            cache[name] = parse_document(p.name, p.read_bytes())
        return cache[name]

    # TF-IDF baseline: fit on TRAIN documents only
    train_docs = sorted({f for _, r in df[df.split == "train"].iterrows() for f in (r.file_a, r.file_b)})
    if not train_docs:
        raise SystemExit("The train split is empty; it is needed to fit the TF-IDF baseline.")
    tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english", ngram_range=(1, 2))
    tfidf.fit([clean_text(doc(f).text) for f in train_docs])

    rows = []
    for i, r in enumerate(df.itertuples(index=False), 1):
        log(f"[{i}/{len(df)}] {r.pair_id}")
        try:
            da, db = doc(r.file_a), doc(r.file_b)
            res = analyze(da, db, settings, ner, sem)
        except (AnalysisError, Exception) as exc:  # keep going; record the failure
            log(f"   skipped: {exc}")
            rows.append({"pair_id": r.pair_id, "split": r.split, "label": r.label, "status": f"error: {exc}"})
            continue
        t = time.perf_counter()
        va, vb = tfidf.transform([clean_text(da.text)]), tfidf.transform([clean_text(db.text)])
        tf = float((va @ vb.T).toarray()[0, 0])
        t_tfidf = time.perf_counter() - t
        tm = res.timings
        rows.append({
            "pair_id": r.pair_id, "split": r.split, "label": int(r.label),
            "category": getattr(r, "category", ""), "status": "ok",
            "E": _nan(res.entity.score if res.entity.available else None),
            "C": _nan(res.citation.score if res.citation.available else None),
            "S": _nan(res.semantic.score if res.semantic.available else None),
            "TFIDF": tf,
            "t_tfidf": t_tfidf,
            "t_ner_cit": tm["preprocess"] + tm["ner_extract"] + tm["entity_match"] + tm["citation"],
            "t_semantic": tm["preprocess"] + tm["semantic"],
            "t_hybrid": tm["total"],
        })
    return pd.DataFrame(rows)


def evaluate_systems(feats: pd.DataFrame, step: float, sbert_label: str) -> pd.DataFrame:
    ok = feats[feats.status == "ok"]
    val, test = ok[ok.split == "val"], ok[ok.split == "test"]
    rt = ok  # runtime averaged over all successfully processed pairs
    systems = [
        ("TF-IDF + cosine", "TFIDF", "t_tfidf"),
        (sbert_label, "S", "t_semantic"),
        ("NER + citation matching", None, "t_ner_cit"),
        ("Full hybrid (NER + citation + SBERT)", None, "t_hybrid"),
    ]
    rows = []
    for name, col, tcol in systems:
        row = {"system": name, "mean_runtime_s": float(rt[tcol].mean()) if len(rt) else np.nan,
               "weights_E_C_S": "", "threshold": np.nan}
        if len(val) == 0 or val.label.nunique() < 2:
            row["status"] = "unavailable: validation split missing or has a single class"
            rows.append(row)
            continue
        if col is not None:
            vs = np.nan_to_num(val[col].values, nan=0.0)
            thr, _ = tune_threshold(val.label.values, vs)
            row["threshold"] = thr
            pred = (np.nan_to_num(test[col].values, nan=0.0) >= thr) if len(test) else None
        else:
            active = (True, True, False) if name.startswith("NER") else (True, True, True)
            tuned = tune_hybrid(val.label.values, val.E.values, val.C.values, val.S.values, active, step)
            row["threshold"] = tuned.threshold
            row["weights_E_C_S"] = "/".join(f"{w:.2f}" for w in tuned.weights)
            pred = apply_hybrid(test.E.values, test.C.values, test.S.values, tuned) if len(test) else None
        if pred is None:
            row["status"] = "unavailable: no test split"
        else:
            m = metrics(test.label.values, pred)
            row.update({k: m[k] for k in ("precision", "recall", "f1", "fpr", "tp", "fp", "tn", "fn", "n")})
            row["status"] = "ok"
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/eval_demo/manifest.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--step", type=float, default=0.1, help="weight grid step for tuning")
    ap.add_argument("--allow-fallback", action="store_true",
                    help="allow clearly labelled fallbacks if spaCy/Sentence-BERT models are unavailable")
    args = ap.parse_args()

    manifest = Path(args.manifest).resolve()
    root, out = manifest.parent, Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_manifest(manifest)
    if "split" in df.columns and df.split.notna().all():
        split_source = "manifest"
    else:
        df = assign_splits(df, args.seed)
        split_source = f"auto (connected components, seed {args.seed})"
    check_leakage(df)
    missing = [f for f in pd.concat([df.file_a, df.file_b]).unique() if not (root / f).exists()]
    if missing:
        raise SystemExit(f"Missing files referenced by the manifest: {missing[:5]}")

    try:
        ner = load_ner_backend(allow_fallback=args.allow_fallback)
        sem = load_semantic_backend(allow_fallback=args.allow_fallback)
    except ModelUnavailableError as exc:
        print(f"ERROR: {exc}\nRe-run with --allow-fallback to evaluate with labelled fallbacks.", file=sys.stderr)
        return 2
    sbert_label = "Sentence-BERT" if not sem.is_fallback else "Sentence-BERT UNAVAILABLE (TF-IDF fallback used)"
    print(f"NER: {ner.name}\nSemantic: {sem.name}\nSplits ({split_source}): "
          f"{df.split.value_counts().to_dict()}")

    settings = AnalysisSettings(allow_fallback=args.allow_fallback)
    feats = compute_features(df, root, settings, ner, sem, print)
    feats.to_csv(out / "pair_features.csv", index=False)
    systems = evaluate_systems(feats, args.step, sbert_label)
    systems.to_csv(out / "system_metrics.csv", index=False)
    abl = run_ablation(feats[feats.status == "ok"], args.step)
    abl.to_csv(out / "ablation.csv", index=False)

    info_path = root / "dataset_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "manifest": str(manifest), "dataset": info.get("name", manifest.parent.name),
        "synthetic_demo": bool(info.get("synthetic", False)),
        "dataset_description": info.get("description", ""),
        "split_source": split_source, "split_counts": df.split.value_counts().to_dict(),
        "label_counts_per_split": {s: df[df.split == s].label.value_counts().to_dict() for s in df.split.unique()},
        "ner_backend": ner.name, "ner_is_fallback": ner.is_fallback,
        "semantic_backend": sem.name, "semantic_is_fallback": sem.is_fallback,
        "weight_grid_step": args.step, "seed": args.seed,
        "tuning": "weights and thresholds tuned on the validation split only; metrics are test-split",
    }
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\n=== System comparison (TEST split) ===")
        print(systems.round(3).to_string(index=False))
        print("\n=== Ablation (TEST split) ===")
        print(abl.round(3).to_string(index=False))
    if meta["synthetic_demo"]:
        print("\nNOTE: this is the tiny SYNTHETIC demo set - not a benchmark; do not report as findings.")
    print(f"\nResults written to {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
