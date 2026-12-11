"""Generate the SYNTHETIC demo dataset and the sample files used by the app.

    python -m experiments.make_demo_dataset

Writes
  data/eval_demo/*.txt, manifest.csv, dataset_info.json   (labelled pairs, fixed splits)
  data/samples/*.txt/.pdf/.docx, demo_pairs.json           (examples for the Compare page)

The dataset is tiny and hand-written for demonstrating/validating the pipeline. It is NOT a
benchmark and results on it must not be reported as research findings. Use your own labelled
corpus (e.g. PAN) via ``python -m experiments.evaluate --manifest <path>``.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .demo_texts import TOPICS, make_verbatim

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "data" / "eval_demo"
SAMPLES = ROOT / "data" / "samples"

# topic -> split. Cross-topic negatives are only formed inside a split (no leakage).
SPLITS = {1: "train", 2: "train", 3: "train", 4: "train", 5: "val", 6: "val", 7: "test", 8: "test"}
CROSS = [(1, 2), (3, 4), (5, 6), (7, 8)]


def write_eval() -> None:
    EVAL.mkdir(parents=True, exist_ok=True)
    docs: dict[str, str] = {}
    for t, d in TOPICS.items():
        docs[f"t{t}_source.txt"] = d["S"]
        docs[f"t{t}_paraphrase.txt"] = d["P"]
        docs[f"t{t}_topical.txt"] = d["N"]
        docs[f"t{t}_verbatim.txt"] = make_verbatim(d["S"])
    for name, text in docs.items():
        (EVAL / name).write_text(text, encoding="utf-8")

    rows = []
    for t in TOPICS:
        sp = SPLITS[t]
        rows += [
            (f"t{t}_verbatim", f"t{t}_source.txt", f"t{t}_verbatim.txt", 1, "verbatim_with_edits", f"topic{t}", sp),
            (f"t{t}_paraphrase", f"t{t}_source.txt", f"t{t}_paraphrase.txt", 1, "paraphrase", f"topic{t}", sp),
            (f"t{t}_topical", f"t{t}_source.txt", f"t{t}_topical.txt", 0, "same_topic_not_copied", f"topic{t}", sp),
        ]
    for a, b in CROSS:
        assert SPLITS[a] == SPLITS[b]
        sp = SPLITS[a]
        rows += [
            (f"x{a}{b}_sources", f"t{a}_source.txt", f"t{b}_source.txt", 0, "different_topic", f"topic{a}+{b}", sp),
            (f"x{a}{b}_para_topical", f"t{a}_paraphrase.txt", f"t{b}_topical.txt", 0, "different_topic", f"topic{a}+{b}", sp),
        ]
    with open(EVAL / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pair_id", "file_a", "file_b", "label", "category", "group_id", "split"])
        w.writerows(rows)
    (EVAL / "dataset_info.json").write_text(json.dumps({
        "name": "PlagiGuard synthetic demo set",
        "synthetic": True,
        "description": "Hand-written demonstration texts (8 topics). Label 1 = text of B was copied "
                       "(verbatim with edits) or paraphrased from A; label 0 = same-topic or different-"
                       "topic text that was NOT derived from A. NOT a benchmark.",
        "n_pairs": len(rows),
    }, indent=2), encoding="utf-8")
    print(f"eval_demo: {len(docs)} documents, {len(rows)} labelled pairs")


def write_samples() -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    t1, t2 = TOPICS[1], TOPICS[2]
    files = {
        "sample_source.txt": t1["S"],
        "sample_paraphrase.txt": t1["P"],
        "sample_verbatim.txt": make_verbatim(t1["S"]),
        "sample_same_topic_original.txt": t1["N"],
        "sample_unrelated.txt": t2["S"],
    }
    for name, text in files.items():
        (SAMPLES / name).write_text(text, encoding="utf-8")

    # DOCX + PDF versions of the source / paraphrase for upload testing
    import docx
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate
    from xml.sax.saxutils import escape

    for stem, text in (("sample_source", t1["S"]), ("sample_paraphrase", t1["P"])):
        d = docx.Document()
        for para in text.strip().split("\n"):
            if para.strip():
                d.add_paragraph(para.strip())
        d.save(SAMPLES / f"{stem}.docx")
        styles = getSampleStyleSheet()
        story = [Paragraph(escape(p.strip()), styles["BodyText"]) for p in text.strip().split("\n") if p.strip()]
        SimpleDocTemplate(str(SAMPLES / f"{stem}.pdf"), pagesize=A4).build(story)

    pairs = [
        {"name": "Paraphrased copy (expected: high similarity indicator)",
         "a": "sample_source.txt", "b": "sample_paraphrase.txt", "truth": "paraphrase of A"},
        {"name": "Near-verbatim copy (expected: high similarity indicator)",
         "a": "sample_source.txt", "b": "sample_verbatim.txt", "truth": "verbatim with small edits"},
        {"name": "Same topic, independent text (expected: low/moderate)",
         "a": "sample_source.txt", "b": "sample_same_topic_original.txt", "truth": "independent, shares a reference"},
        {"name": "Unrelated topics (expected: low)",
         "a": "sample_source.txt", "b": "sample_unrelated.txt", "truth": "different topic"},
        {"name": "Same paraphrase pair as PDF vs DOCX (format test)",
         "a": "sample_source.pdf", "b": "sample_paraphrase.docx", "truth": "paraphrase of A"},
    ]
    (SAMPLES / "demo_pairs.json").write_text(json.dumps({
        "note": "Synthetic, hand-written demonstration texts - not real student work and not a benchmark.",
        "pairs": pairs}, indent=2), encoding="utf-8")
    print(f"samples: {len(files)} txt + pdf/docx in {SAMPLES}")


if __name__ == "__main__":
    write_eval()
    write_samples()
