# PlagiGuard AI — Intelligent Academic Similarity Analysis

Research prototype for **“NER-Based Plagiarism Detection Through Entity and Citation Matching.”**
It compares a suspicious document (A) with a candidate source (B) using three independent signals and fuses them:

| Signal | Method | Score |
|---|---|---|
| Named entities | spaCy NER (+ heuristic technical terms), normalised, type-weighted, context-checked matching | **E** |
| Citation patterns | numeric / author-year / DOI extraction, source identity resolution, LCCS, Greedy Citation Tiling, CPA-inspired proximity | **C** |
| Semantic similarity | Sentence-BERT (`all-MiniLM-L6-v2`) embeddings of sentence windows, cosine similarity | **S** |

`P = wE·E + wC·C + wS·S` (weights ≥ 0, normalised to sum to 1). **P is a similarity indicator, not proof of plagiarism.**

### Architecture & Detection Pipeline

```mermaid
flowchart TB
    subgraph Inputs["Input Documents (In-Memory)"]
        A["Document A (Suspicious)<br/>PDF / DOCX / TXT"]
        B["Document B (Candidate Source)<br/>PDF / DOCX / TXT"]
    end

    Parse["document_parser.py<br/>PyMuPDF · python-docx · TXT validation"]
    Prep["preprocessing.py<br/>Text cleaning · Body/Reference split · Sentence segmentation"]

    A --> Parse
    B --> Parse
    Parse --> Prep

    subgraph Signals["Three Independent Similarity Signals"]
        direction TB
        subgraph Ent["Entity Branch"]
            NER["ner_extractor.py<br/>spaCy NER + TECH heuristics"]
            EM["entity_matcher.py<br/>Type-weighted Jaccard & Containment<br/>+ Context-word check"]
            NER --> EM
        end

        subgraph Cit["Citation Branch"]
            CE["citation_extractor.py<br/>In-text citations · Refs · DOIs"]
            CM["citation_matcher.py<br/>Union-Find identity · LCCS<br/>GCT · CPA-inspired · Overlap"]
            CE --> CM
        end

        subgraph Sem["Semantic Branch"]
            CH["Sentence Windows<br/>(default 2 sentences/chunk)"]
            SM["semantic_matcher.py<br/>Sentence-BERT cosine similarity<br/>Greedy non-overlapping pairs"]
            CH --> SM
        end
    end

    Prep --> NER
    Prep --> CE
    Prep --> CH

    EM -->|"E (0–1)"| Fuse
    CM -->|"C (0–1 or n/a)"| Fuse
    SM -->|"S (0–1)"| Fuse

    Fuse["score_fusion.py<br/>P = wE·E + wC·C + wS·S<br/>(re-normalises unavailable signals)"]

    subgraph Outputs["UI, Persistence & Export"]
        UI["app.py (Streamlit)<br/>Gauge · Passages · Entities · Citations"]
        Rep["report_generator.py<br/>TXT & PDF (ReportLab) Reports"]
        DB["database.py<br/>SQLite History (scores only)"]
    end

    Fuse --> UI
    Fuse --> Rep
    Fuse --> DB
```

---------------------------------------------------------------------------------------------------

## 1. Windows installation (recommended path)

1. Install **Python 3.10 – 3.12** from python.org (tick *“Add python.exe to PATH”*).
   (Python 3.13 works for the app, but PyTorch wheels for the newest Python versions can lag.)
2. Open *Command Prompt* in this folder and run:

```bat
setup_windows.bat
```

This creates `.venv`, installs `requirements.txt`, and downloads the models.
Manual equivalent:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m src.download_models
```

3. Start the app:

```bat
run_app.bat
```
or `streamlit run app.py` (with the virtual environment activated). The browser opens at <http://localhost:8501>.

### Models
| Model | Command | Notes |
|---|---|---|
| spaCy `en_core_web_sm` | `python -m spacy download en_core_web_sm` | default, fast |
| spaCy `en_core_web_trf` (better, as in the project slides) | `pip install spacy-transformers` then `python -m spacy download en_core_web_trf` | picked automatically when installed (order: trf → lg → md → sm). Force one with `set PLAGIGUARD_SPACY_MODEL=en_core_web_lg` |
| Sentence-BERT `all-MiniLM-L6-v2` | downloaded on first use (~90 MB) or `python -m src.download_models` | needs internet **once**; cached afterwards |

macOS/Linux: same steps with `python3`, `source .venv/bin/activate`.

## 2. Using the app

1. **Dashboard** – overview, workflow diagram, history, disclaimer.
2. **Compare Documents** – drag & drop PDF/DOCX/TXT (≤ 15 MB each) or load a *demo pair*. Open *Scoring configuration* to change weights, the flagging threshold, passage size and the pair threshold.
3. **Results** – gauge + component cards, and tabs: Overview · Matched Passages · Entity Analysis · Citation Analysis · Methodology and Limitations. Download **PDF / TXT** reports.
4. **Research Evaluation** – reads `results/*.csv` produced by `experiments/` (see §4).

## 3. Project layout

```
app.py                      Streamlit UI
src/document_parser.py      PDF (PyMuPDF) / DOCX (python-docx) / TXT extraction, validation, scanned-PDF warning
src/preprocessing.py        cleaning, reference-section split, sentence segmentation, chunking
src/ner_extractor.py        spaCy NER + TECH heuristics + normalisation (labelled regex fallback)
src/citation_extractor.py   in-text citations, reference-list entries, DOIs, source aliases
src/entity_matcher.py       entity matching and E score
src/citation_matcher.py     LCCS, GCT, CPA-inspired proximity, source overlap -> C
src/semantic_matcher.py     Sentence-BERT chunk similarity -> S, passage pairs, highlighting
src/score_fusion.py         weight normalisation, P, categories
src/report_generator.py     TXT and PDF (ReportLab) reports
src/pipeline.py             orchestration            src/database.py  SQLite history (scores only)
experiments/evaluate.py     4-system comparison      experiments/ablation.py  leave-one-signal-out
experiments/common.py       metrics + tuning         experiments/make_demo_dataset.py  synthetic demo data
tests/                      pytest suite
data/samples/               labelled demo pairs (TXT, PDF, DOCX)     data/eval_demo/  synthetic eval set
```

## 4. Research evaluation procedure

```bat
python -m experiments.evaluate --manifest data\eval_demo\manifest.csv --out results
python -m experiments.ablation --features results\pair_features.csv --out results
```

* **Manifest CSV**: `pair_id,file_a,file_b,label[,group_id][,split]` (label 1 = B is the copied/paraphrased source of A). Paths are relative to the manifest.
* **No leakage**: each document must lie in exactly one split (the run aborts otherwise); without a `split` column, pairs are split 60/20/20 by connected component of shared documents. TF-IDF is fitted on **train** documents only.
* **Tuning on validation only**: threshold (all systems) and weights (grid search, step 0.1) are chosen on the **val** split; **test** metrics are computed once.
* **Systems**: TF-IDF + cosine · Sentence-BERT · NER + citation · full hybrid. **Ablation**: hybrid without NER / citation / semantic.
* **Outputs** (`results/`): `system_metrics.csv`, `ablation.csv`, `pair_features.csv`, `run_meta.json` – precision, recall, F1, false-positive rate, runtime. Undefined metrics stay empty; the dashboard labels unavailable results.
* If a model is missing the run stops unless `--allow-fallback` is given, and fallback rows are labelled in the CSV and dashboard.

```mermaid
flowchart LR
    Man["manifest.csv<br/>pair_id, file_a, file_b, label"] --> Split["Connected-Component Split<br/>60% train / 20% val / 20% test<br/>(zero document leakage)"]
    Split --> Train["train split<br/>Fit TF-IDF baseline only"]
    Split --> Val["val split<br/>Tune thresholds &<br/>grid-search fusion weights"]
    Split --> Test["test split<br/>Single evaluation:<br/>TF-IDF · SBERT · NER+Cit · Hybrid"]
    Train --> Test
    Val --> Test
    Test --> Out1["results/system_metrics.csv<br/>results/pair_features.csv<br/>results/run_meta.json"]
    Out1 --> Abl["experiments/ablation.py<br/>Leave-one-signal-out<br/>(w/o Entity, Citation, Semantic)"]
    Abl --> Out2["results/ablation.csv"]
    Out1 --> Dash["Streamlit UI<br/>Research Evaluation Tab"]
    Out2 --> Dash
```

> **The bundled `data/eval_demo` set is 32 hand-written, synthetic pairs – it only demonstrates that the code runs.** The test split holds 8 pairs, so differences between systems are *not* meaningful. For real conclusions (e.g. the project’s PAN-based plan) build a manifest from a larger labelled corpus and re-run. No result in this repository is a claim that the hybrid outperforms other detectors. `results/` is shipped empty on purpose.

Generate/refresh the demo data: `python -m experiments.make_demo_dataset`.

## 5. Tests

```bat
python -m pytest -q
```
Covers parsing (TXT/DOCX/PDF, corrupt, empty, scanned), preprocessing, NER, entity/citation/semantic matching, fusion maths, reports (incl. non-Latin text), invalid documents and the experiment utilities. The test of the real Sentence-BERT model is skipped automatically when the model cannot be downloaded; the other semantic tests use a clearly named *test double* encoder, not Sentence-BERT.

## 6. Privacy

Documents are parsed **in memory** (no temp files, nothing written to disk) and processed locally; no third-party services are called after the one-time model download. SQLite history (`data/history.db`) stores filenames and scores only; *Clear history* removes it.

## 7. Method notes and limitations

* **Entity score** – type weights (PERSON/ORG/TECH/PRODUCT 1.0, places 0.6, DATE 0.3), ubiquitous entities ignored, additive smoothing, and every shared entity must have lexically related context in both documents (`E = (0.5·J + 0.5·containment_A)·(0.5 + 0.5·support)`).
* **Citation score** – source identity via DOI → title → first-author+year (union-find). Bare numbers from two documents are *never* assumed to be the same source; if only numbers match, the result is flagged **heuristic** (weight 0.4). If a document has no citations the signal is reported as **unavailable** (not 0) and weights are re-normalised (switchable).
* CPA is *inspired by* Gipp’s method (sentence/paragraph proximity only; no section hierarchy). LCCS allows gaps, as in Gipp & Beel.
* **Semantic score** – similarity-weighted share of Document A covered by non-overlapping passage pairs above the cosine threshold. Not a calibrated probability. Default thresholds/weights are **untuned**.
* English academic text only; scanned PDFs need OCR first; reference parsing is regex-based; `en_core_web_sm` misses some person names (use `lg`/`trf`).
* The TF-IDF fallback exists only for machines where Sentence-BERT cannot be downloaded; it is off by default, opt-in via a checkbox, and labelled everywhere (UI banner, reports, CSVs).

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `Semantic model unavailable` | First run needs internet to download the model. Check proxy/firewall; run `python -m src.download_models`; then press *Retry model loading*. |
| `No spaCy English model` | `python -m spacy download en_core_web_sm` |
| `streamlit` not recognised | Activate the venv (`.venv\Scripts\activate`) or use `python -m streamlit run app.py`. |
| `pip install` fails for torch | Use Python 3.10–3.12, or `pip install torch --index-url https://download.pytorch.org/whl/cpu`. |
| PDF shows “scanned / no extractable text” | OCR it first (e.g. OCRmyPDF), then upload the searchable PDF. |
| Port in use | `streamlit run app.py --server.port 8600` |
| Slow on long documents | Increase *Sentences per passage* or use `en_core_web_sm`; chunks are capped automatically. |

# PlagiGuard
# Nikhil Kumar
# Shorya
# Jaipal Prakash
