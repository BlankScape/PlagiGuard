"""Pre-download the models used by PlagiGuard AI:   python -m src.download_models"""
from __future__ import annotations

import subprocess
import sys

from .config import SBERT_MODEL


def main() -> int:
    ok = True
    print("1/2  spaCy English model (en_core_web_sm) ...")
    r = subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
    ok &= r.returncode == 0
    print(f"2/2  Sentence-BERT model {SBERT_MODEL} ...")
    try:
        from sentence_transformers import SentenceTransformer

        SentenceTransformer(SBERT_MODEL)
        print("     OK")
    except Exception as exc:
        ok = False
        print(f"     FAILED: {exc}")
    print("All models ready." if ok else "Some models could not be downloaded - see messages above.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
