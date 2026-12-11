import numpy as np
import pandas as pd

from experiments.ablation import run_ablation
from experiments.common import fused, metrics, tune_hybrid, tune_threshold
from experiments.evaluate import assign_splits, check_leakage


def test_metrics_and_undefined_values():
    m = metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["fpr"] == 0.5
    assert np.isnan(metrics([0, 0], [0, 0])["precision"])


def test_fused_handles_nan():
    E, C, S = np.array([0.5, 0.5]), np.array([np.nan, 1.0]), np.array([0.5, 0.5])
    p = fused(E, C, S, (0.25, 0.5, 0.25))
    assert p[0] == 0.5 and abs(p[1] - (0.25 * 0.5 + 0.5 * 1 + 0.25 * 0.5)) < 1e-12


def test_tuning_perfect_separation():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    t, m = tune_threshold(y, s)
    assert m["f1"] == 1.0 and 0.2 < t <= 0.8
    tuned = tune_hybrid(y, s, s, s)
    assert tuned.val_metrics["f1"] == 1.0 and abs(sum(tuned.weights) - 1) < 1e-9


def test_split_has_no_leakage():
    df = pd.DataFrame({"pair_id": range(6), "file_a": list("aabbcd"), "file_b": list("xyzzwv"),
                       "label": [1, 0, 1, 0, 1, 0]})
    out = assign_splits(df, 1)
    check_leakage(out)  # exits on leakage
    for d in set(df.file_a) | set(df.file_b):
        rows = out[(out.file_a == d) | (out.file_b == d)]
        assert rows.split.nunique() == 1


def test_ablation_labels_unavailable():
    feats = pd.DataFrame({"split": ["test"], "label": [1], "E": [0.5], "C": [0.5], "S": [0.5]})
    assert run_ablation(feats)["status"].str.startswith("unavailable").all()
