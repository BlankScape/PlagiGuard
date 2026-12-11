"""Central configuration and default settings for PlagiGuard AI."""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
SAMPLES_DIR = DATA_DIR / "samples"
HISTORY_DB = Path(os.environ.get("PLAGIGUARD_DB", DATA_DIR / "history.db"))

APP_NAME = "PlagiGuard AI"
APP_SUBTITLE = "Intelligent Academic Similarity Analysis"

# ---- Upload validation ------------------------------------------------------
ALLOWED_EXTENSIONS = (".pdf", ".docx", ".txt")
MAX_FILE_BYTES = 15 * 1024 * 1024  # 15 MB
MIN_WORDS = 20  # below this a document is considered empty / too short

# ---- Models -----------------------------------------------------------------
SBERT_MODEL = os.environ.get("PLAGIGUARD_SBERT_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
# Tried in order; override with PLAGIGUARD_SPACY_MODEL=en_core_web_sm (single model).
_env_spacy = os.environ.get("PLAGIGUARD_SPACY_MODEL")
SPACY_MODEL_PREFERENCE = (
    (_env_spacy,)
    if _env_spacy
    else ("en_core_web_trf", "en_core_web_lg", "en_core_web_md", "en_core_web_sm")
)


@dataclass
class AnalysisSettings:
    """User-configurable settings for one analysis run.

    NOTE: the default weights / thresholds below are *untuned starting points*.
    Research use requires tuning them on labelled validation data
    (see experiments/evaluate.py).
    """

    w_entity: float = 0.30
    w_citation: float = 0.30
    w_semantic: float = 0.40
    flag_threshold: float = 0.50
    # semantic matching
    chunk_sentences: int = 2          # sentences per passage chunk
    pair_threshold: float = 0.65      # cosine threshold for a "related passage pair"
    fallback_pair_threshold: float = 0.40  # used only when the TF-IDF fallback is active
    top_pairs: int = 25               # passage pairs kept for display
    max_chunks: int = 1500            # per document (stride grows beyond this)
    # entity matching
    entity_smoothing: float = 1.0
    entity_support_threshold: float = 0.15
    # behaviour
    renormalize_missing: bool = True  # drop an unavailable signal and re-scale the others
    allow_fallback: bool = False      # permit clearly-labelled fallbacks if models are missing

    def to_dict(self) -> dict:
        return asdict(self)
