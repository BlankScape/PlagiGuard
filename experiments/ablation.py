"""Ablation study for the hybrid model.

Re-uses the per-pair component scores written by ``experiments.evaluate`` (no recomputation):

    python -m experiments.ablation --features results/pair_features.csv --out results

For every variant (full, w/o NER, w/o citation, w/o semantic) weights and threshold are
re-tuned on the VALIDATION split only and then evaluated once on the TEST split.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import apply_hybrid, metrics, tune_hybrid

VARIANTS = {
    "Full hybrid (E+C+S)": (True, True, True),
    "w/o NER (C+S)": (False, True, True),
    "w/o citation matching (E+S)": (True, False, True),
    "w/o semantic similarity (E+C)": (True, True, False),
}


def run_ablation(features: pd.DataFrame, step: float = 0.1) -> pd.DataFrame:
    rows = []
    val = features[features["split"] == "val"]
    test = features[features["split"] == "test"]
    for name, active in VARIANTS.items():
        row = {"variant": name, "weights_E_C_S": "", "threshold": np.nan}
        if len(val) == 0 or val["label"].nunique() < 2:
            row["status"] = "unavailable: validation split missing or has a single class"
            rows.append(row)
            continue
        tuned = tune_hybrid(val["label"].values, val["E"].values, val["C"].values, val["S"].values,
                            active, step)
        row["weights_E_C_S"] = "/".join(f"{w:.2f}" for w in tuned.weights)
        row["threshold"] = tuned.threshold
        row["val_f1"] = tuned.val_metrics["f1"]
        if len(test) == 0:
            row["status"] = "unavailable: no test split"
        else:
            pred = apply_hybrid(test["E"].values, test["C"].values, test["S"].values, tuned)
            m = metrics(test["label"].values, pred)
            row.update({k: m[k] for k in ("precision", "recall", "f1", "fpr", "tp", "fp", "tn", "fn", "n")})
            row["status"] = "ok"
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="results/pair_features.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--step", type=float, default=0.1, help="weight grid step")
    args = ap.parse_args()
    feats = pd.read_csv(args.features)
    df = run_ablation(feats, args.step)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "ablation.csv", index=False)
    print(df.to_string(index=False))
    print(f"\nWritten to {out / 'ablation.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
