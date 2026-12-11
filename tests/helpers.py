"""Shared test fixtures: small labelled texts and a deterministic fake sentence encoder."""
import re
from pathlib import Path

import numpy as np

_S = Path(__file__).resolve().parent.parent / "data" / "samples"
SOURCE = (_S / "sample_source.txt").read_text(encoding="utf-8")
PARAPHRASE = (_S / "sample_paraphrase.txt").read_text(encoding="utf-8")
UNRELATED = (_S / "sample_unrelated.txt").read_text(encoding="utf-8")

# Concept groups: words in one group map to the same embedding axis, imitating "same meaning,
# different wording". This is a TEST double, not Sentence-BERT.
CONCEPTS = [
    {"recurrent", "recurrence", "sequence", "transduction", "sequential"},
    {"transformer", "attention", "self-attention"},
    {"parallelise", "parallelism", "parallel"},
    {"bert", "bidirectional", "encoder", "pre-trained"},
    {"gpt-3", "decoder", "parameters", "few-shot"},
]


def fake_encoder(texts):
    out = np.zeros((len(texts), len(CONCEPTS) + 1))
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z0-9\-]+", t.lower()):
            for k, group in enumerate(CONCEPTS):
                if w in group:
                    out[i, k] += 1
        out[i, -1] = 0.01
    return out
