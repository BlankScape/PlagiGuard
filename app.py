"""PlagiGuard AI - Intelligent Academic Similarity Analysis (Streamlit front-end).

Run with:  streamlit run app.py
All processing is local; uploaded documents are parsed in memory and never written to disk.
"""
from __future__ import annotations

import json
import subprocess
import sys
import traceback
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import database
from src.citation_matcher import CitationMatchResult
from src.config import (APP_NAME, APP_SUBTITLE, MAX_FILE_BYTES, PROJECT_ROOT, RESULTS_DIR, SAMPLES_DIR,
                        AnalysisSettings)
from src.document_parser import DocumentParseError, human_size, parse_document
from src.ner_extractor import ModelUnavailableError, load_ner_backend
from src.pipeline import AnalysisError, AnalysisResult, analyze
from src.report_generator import DISCLAIMER, LIMITATIONS, METHODOLOGY, build_pdf_report, build_txt_report
from src.score_fusion import normalize_weights
from src.semantic_matcher import highlight_pair, load_semantic_backend
from src.ui_style import COLORS, CSS, chip, file_card, flat, logo, metric_card, note

st.set_page_config(page_title=f"{APP_NAME} - {APP_SUBTITLE}", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)

PAGES = ["Dashboard", "Compare Documents", "Results", "Research Evaluation", "Methodology"]


# --------------------------------------------------------------------------- helpers
def stretch(fn, *args, **kwargs):
    """Call a Streamlit widget at full width across Streamlit versions."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)


def html(s: str):
    st.markdown(flat(s), unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 300) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Segoe UI, Inter, sans-serif", color="#0F1B33", size=13),
        legend=dict(orientation="h", y=-0.2),
    )
    fig.update_xaxes(gridcolor="#E7ECF6", zeroline=False)
    fig.update_yaxes(gridcolor="#E7ECF6", zeroline=False)
    return fig


def fmt(v, digits: int = 2) -> str:
    return "n/a" if v is None or (isinstance(v, float) and pd.isna(v)) else f"{v:.{digits}f}"


def init_state():
    ss = st.session_state
    ss.setdefault("page", "Dashboard")
    ss.setdefault("docs", {"A": None, "B": None})
    ss.setdefault("result", None)
    ss.setdefault("up_n", 0)
    ss.setdefault("model_reload", 0)
    defaults = AnalysisSettings()
    ss.setdefault("w_entity", defaults.w_entity)
    ss.setdefault("w_citation", defaults.w_citation)
    ss.setdefault("w_semantic", defaults.w_semantic)
    ss.setdefault("flag_threshold", defaults.flag_threshold)
    ss.setdefault("chunk_sentences", defaults.chunk_sentences)
    ss.setdefault("pair_threshold", defaults.pair_threshold)
    ss.setdefault("renormalize_missing", defaults.renormalize_missing)
    ss.setdefault("allow_fallback", defaults.allow_fallback)


def current_settings() -> AnalysisSettings:
    ss = st.session_state
    return AnalysisSettings(
        w_entity=ss.w_entity, w_citation=ss.w_citation, w_semantic=ss.w_semantic,
        flag_threshold=ss.flag_threshold, chunk_sentences=int(ss.chunk_sentences),
        pair_threshold=ss.pair_threshold, renormalize_missing=ss.renormalize_missing,
        allow_fallback=ss.allow_fallback,
    )


@st.cache_resource(show_spinner=False)
def _load_ner(allow_fallback: bool, nonce: int):
    try:
        return load_ner_backend(allow_fallback), None
    except ModelUnavailableError as exc:
        return None, str(exc)


@st.cache_resource(show_spinner=False)
def _load_semantic(allow_fallback: bool, nonce: int):
    try:
        return load_semantic_backend(allow_fallback=allow_fallback), None
    except ModelUnavailableError as exc:
        return None, str(exc)


init_state()
if "nav_to" in st.session_state:  # navigation requested by a button (must run before the radio exists)
    st.session_state.page = st.session_state.pop("nav_to")


def goto(page: str):
    st.session_state.nav_to = page


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    html(f'<div class="pg-brand">{logo(42)}<div><div class="t">{APP_NAME}</div>'
         f'<div class="s">{APP_SUBTITLE}</div></div></div>')
    st.radio("Navigation", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    html('<div class="pg-side-note"><b>Privacy:</b> documents are processed locally, parsed in memory '
         'and never stored. History keeps only filenames and scores.</div>')
    html('<div class="pg-side-note">Scores are <b>similarity indicators</b>, not proof of plagiarism. '
         'Human review is required.</div>')


# --------------------------------------------------------------------------- pages
def page_dashboard():
    html(f"""
    <div class="pg-hero"><div class="pg-hero-head">{logo(64)}<div>
    <span class="pg-tag">NER</span><span class="pg-tag">Citation matching</span><span class="pg-tag">Sentence-BERT</span>
    <h1>{APP_NAME}</h1><div class="sub">{APP_SUBTITLE}</div></div></div>
    <p>A research prototype for <b>NER-based plagiarism detection through entity and citation matching</b>.
    It compares a suspicious document with a candidate source using three independent signals -
    named entities, citation patterns and contextual sentence embeddings - and fuses them into an
    interpretable, explainable similarity report.</p></div>""")
    st.write("")
    c1, c2 = st.columns([1, 3])
    with c1:
        st.button("➕  Start New Analysis", type="primary", on_click=goto, args=("Compare Documents",),
                  use_container_width=True)

    st.subheader("Three detection techniques")
    a, b, c = st.columns(3)
    for col, key, title, body, chips in (
        (a, "E", "Named Entity Recognition",
         "Extracts people, organisations, places, dates, products and technical terms with spaCy, "
         "normalises them and matches the shared ones. Shared entities only count fully when their "
         "surrounding context is also related.", ["PERSON", "ORG", "GPE", "DATE", "TECH"]),
        (b, "C", "Citation pattern matching",
         "Parses numeric and author-year citations plus DOIs and reference lists, resolves which source "
         "each citation denotes, and compares sequences (LCCS, tiling) and co-citation proximity (CPA-inspired).",
         ["LCCS", "Tiling", "CPA", "DOI"]),
        (c, "S", "Semantic similarity",
         "Sentence-BERT embeddings of sentence windows are compared by cosine similarity, finding "
         "paraphrased passages whose wording differs but whose meaning is close.", ["all-MiniLM-L6-v2", "cosine"]),
    ):
        with col:
            html(f'<div class="pg-card" style="border-top:4px solid {COLORS[key]}"><h4>{title}</h4><p>{body}</p>'
                 + "".join(chip(x, key) + " " for x in chips) + "</div>")

    st.subheader("How documents are processed")
    html("""
    <div class="pg-card"><div class="pg-flow">
      <div class="col"><div class="box">Document A<small>suspicious</small></div><div class="box">Document B<small>candidate source</small></div></div>
      <div class="arrow">➜</div>
      <div class="col"><div class="box">Preprocessing<small>extract · clean · segment · split references</small></div></div>
      <div class="arrow">➜</div>
      <div class="col"><div class="box E">NER + entity matching<small>→ E</small></div><div class="box C">Citation extraction + LCCS / CPA<small>→ C</small></div><div class="box S">Sentence-BERT + cosine<small>→ S</small></div></div>
      <div class="arrow">➜</div>
      <div class="col"><div class="box F">Fusion<small>P = wE·E + wC·C + wS·S</small></div></div>
      <div class="arrow">➜</div>
      <div class="col"><div class="box">Report<small>evidence · PDF / TXT</small></div></div>
    </div></div>""")

    st.subheader("Recent analyses")
    rows = database.recent(8)
    if rows:
        df = pd.DataFrame(rows)[["ts", "file_a", "file_b", "e", "c", "s", "p", "category"]]
        df.columns = ["Time", "Document A", "Document B", "E", "C", "S", "P (hybrid)", "Category"]
        stretch(st.dataframe, df.round(3), hide_index=True)
        if st.button("Clear history"):
            database.clear()
            st.rerun()
    else:
        html('<div class="pg-card"><p>No analyses yet. History stores only filenames and scores - '
             'never document text.</p></div>')

    st.write("")
    html(note(f"<b>Disclaimer.</b> {DISCLAIMER}", "warn"))


def load_entry(name: str, data: bytes, source: str) -> dict:
    entry = {"name": name, "size": len(data), "source": source, "doc": None, "error": None}
    try:
        doc = parse_document(name, data)
        entry["doc"] = doc
        if not doc.has_text:
            entry["error"] = (doc.warnings[0] if doc.warnings else "No readable text found.")
    except DocumentParseError as exc:
        entry["error"] = str(exc)
    except Exception as exc:  # defensive: never crash on a bad upload
        entry["error"] = f"Unexpected error while reading the file: {exc}"
    return entry


def upload_slot(slot: str, title: str, subtitle: str):
    ss = st.session_state
    st.markdown(f"#### {title}")
    st.caption(subtitle)
    f = st.file_uploader(title, type=["pdf", "docx", "txt"], key=f"up_{slot}_{ss.up_n}",
                         label_visibility="collapsed", help=f"PDF, DOCX or TXT, up to {human_size(MAX_FILE_BYTES)}")
    entry = ss.docs[slot]
    if f is not None:
        sig = (f.name, f.size)
        if entry is None or entry.get("sig") != sig:
            entry = load_entry(f.name, f.getvalue(), "upload")
            entry["sig"] = sig
            ss.docs[slot] = entry
    elif entry is not None and entry["source"] == "upload":
        ss.docs[slot] = entry = None

    if entry:
        doc = entry["doc"]
        ext = Path(entry["name"]).suffix.lower() or ".txt"
        if entry["error"]:
            html(file_card(entry["name"], ext, human_size(entry["size"]), "Error", "bad"))
            st.error(entry["error"])
        else:
            det = f"{human_size(entry['size'])} · {doc.word_count:,} words"
            if doc.page_count:
                det += f" · {doc.page_count} page(s)"
            if entry["source"] == "demo":
                det += " · demo file"
            html(file_card(entry["name"], ext, det, "Warning" if doc.warnings else "Ready",
                           "warn" if doc.warnings else "ok"))
            for w in doc.warnings:
                st.warning(w)


def page_compare():
    ss = st.session_state
    st.title("Compare Documents")
    st.caption("Upload a suspicious document (A) and a candidate source (B). Files are read in memory only.")

    pairs = []
    pj = SAMPLES_DIR / "demo_pairs.json"
    if pj.exists():
        pairs = json.loads(pj.read_text(encoding="utf-8"))["pairs"]
    if pairs:
        with st.expander("Try a labelled demo pair (synthetic, hand-written texts)"):
            names = [p["name"] for p in pairs]
            pick = st.selectbox("Demo pair", names, label_visibility="collapsed")
            if st.button("Load demo pair"):
                p = pairs[names.index(pick)]
                ss.up_n += 1
                for slot, key in (("A", "a"), ("B", "b")):
                    path = SAMPLES_DIR / p[key]
                    ss.docs[slot] = load_entry(path.name, path.read_bytes(), "demo")
                st.rerun()

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        upload_slot("A", "Document A", "Suspicious academic document")
    with col_b:
        upload_slot("B", "Document B", "Candidate source document")

    with st.expander("⚙️  Scoring configuration (weights, threshold, models)"):
        st.markdown("**Hybrid score:**  P = wE·E + wC·C + wS·S  (weights are normalised to sum to 1)")
        x, y, z = st.columns(3)
        x.slider("Entity weight wE", 0.0, 1.0, key="w_entity", step=0.05)
        y.slider("Citation weight wC", 0.0, 1.0, key="w_citation", step=0.05)
        z.slider("Semantic weight wS", 0.0, 1.0, key="w_semantic", step=0.05)
        try:
            nw = normalize_weights(ss.w_entity, ss.w_citation, ss.w_semantic)
            st.caption(f"Normalised weights → E {nw[0]:.2f} · C {nw[1]:.2f} · S {nw[2]:.2f}")
        except ValueError as exc:
            st.error(str(exc))
        p, q, r = st.columns(3)
        p.slider("Flagging threshold", 0.05, 0.95, key="flag_threshold", step=0.05)
        q.slider("Sentences per passage", 1, 4, key="chunk_sentences")
        r.slider("Passage-pair cosine threshold", 0.30, 0.95, key="pair_threshold", step=0.01)
        st.checkbox("Re-normalise weights when a signal is unavailable (e.g. no citations)",
                    key="renormalize_missing")
        st.checkbox("Allow clearly labelled fallbacks if a model cannot be loaded "
                    "(TF-IDF instead of Sentence-BERT / regex instead of spaCy)", key="allow_fallback")
        st.caption("Defaults are untuned starting points. Tune weights and threshold on labelled "
                   "validation data (see Research Evaluation).")

    ea, eb = ss.docs["A"], ss.docs["B"]
    ready = bool(ea and eb and not ea["error"] and not eb["error"])
    st.write("")
    run = st.button("🔍  Compare Documents", type="primary", disabled=not ready)
    if not ready:
        st.caption("Upload two readable documents to enable the comparison.")
    if ready and run:
        run_analysis(ea["doc"], eb["doc"])


def run_analysis(doc_a, doc_b):
    ss = st.session_state
    settings = current_settings()
    try:
        normalize_weights(settings.w_entity, settings.w_citation, settings.w_semantic)
    except ValueError as exc:
        st.error(f"Invalid weights: {exc}")
        return
    bar = st.progress(0.0, text="Loading models…")

    def progress(frac: float, msg: str):
        bar.progress(min(1.0, frac), text=msg)

    try:
        with st.spinner("Loading spaCy model…"):
            ner, err = _load_ner(settings.allow_fallback, ss.model_reload)
        if err:
            bar.empty()
            st.error(f"NER model unavailable.\n\n{err}")
            _retry_button()
            return
        with st.spinner("Loading Sentence-BERT model (first run downloads ~90 MB)…"):
            sem, err = _load_semantic(settings.allow_fallback, ss.model_reload)
        if err:
            bar.empty()
            st.error(f"Semantic model unavailable.\n\n{err}\n\nTick "
                     "“Allow clearly labelled fallbacks” in the scoring configuration to continue "
                     "with a TF-IDF fallback (results will be labelled as NOT Sentence-BERT).")
            _retry_button()
            return
        result = analyze(doc_a, doc_b, settings, ner, sem, progress)
    except AnalysisError as exc:
        bar.empty()
        st.error(str(exc))
        return
    except Exception as exc:
        bar.empty()
        st.error(f"The analysis failed unexpectedly: {exc}")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())
        return
    bar.empty()
    try:
        database.add_analysis(result)
    except Exception:
        pass
    ss.result = result
    goto("Results")
    st.rerun()


def _retry_button():
    if st.button("Retry model loading"):
        st.session_state.model_reload += 1
        st.rerun()


# ---- results -----------------------------------------------------------------
def gauge(p: float, threshold: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p, number=dict(valueformat=".2f", font=dict(size=46, color="#0B1B3A")),
        gauge=dict(
            axis=dict(range=[0, 1], tickwidth=1, tickcolor="#9FB0D0"),
            bar=dict(color="#2F6FED", thickness=0.28),
            bgcolor="white", borderwidth=0,
            steps=[dict(range=[0, 0.6 * threshold], color="#EAF0FB"),
                   dict(range=[0.6 * threshold, threshold], color="#D8E3F8"),
                   dict(range=[threshold, 1], color="#BCD0F6")],
            threshold=dict(line=dict(color="#0B1B3A", width=3), thickness=0.8, value=threshold),
        )))
    return style_fig(fig, 250)


def category_chip(r: AnalysisResult) -> str:
    kind = "bad" if r.fusion.flagged else ("warn" if r.fusion.score >= 0.6 * r.fusion.threshold else "ok")
    return chip(r.fusion.category, kind)


def page_results():
    r: AnalysisResult | None = st.session_state.result
    st.title("Results")
    if r is None:
        html('<div class="pg-card"><p>No analysis yet. Upload two documents on the '
             '<b>Compare Documents</b> page.</p></div>')
        st.button("Start New Analysis", type="primary", on_click=goto, args=("Compare Documents",))
        return
    f = r.fusion
    top, d1, d2 = st.columns([4, 1, 1])
    with top:
        st.markdown(f"**{r.doc_a.filename}**  ⟷  **{r.doc_b.filename}**")
        st.caption(f"Analysed {r.timestamp} · NER: {r.ner_backend} · Semantic: {r.semantic_backend}")
    with d1:
        stretch(st.download_button, "⬇ PDF report", build_pdf_report(r), file_name="plagiguard_report.pdf",
                mime="application/pdf")
    with d2:
        stretch(st.download_button, "⬇ TXT report", build_txt_report(r), file_name="plagiguard_report.txt",
                mime="text/plain")

    if r.ner_is_fallback or r.semantic_is_fallback:
        parts = []
        if r.semantic_is_fallback:
            parts.append("<b>Semantic similarity used a TF-IDF FALLBACK - it is NOT Sentence-BERT</b> and "
                         "cannot recognise paraphrases the way the transformer model does.")
        if r.ner_is_fallback:
            parts.append("<b>NER used a regex FALLBACK</b> instead of a spaCy model.")
        html(note(" ".join(parts), "warn"))
        st.write("")

    g, m1, m2, m3 = st.columns([1.5, 1, 1, 1])
    with g:
        st.plotly_chart(gauge(f.score, f.threshold), key="gauge", **_pc())
        html(f'<div style="text-align:center;margin-top:-1.2rem">{category_chip(r)}<div class="pg-card" '
             f'style="margin-top:.5rem;padding:.4rem .8rem;border-radius:10px"><span style="font-size:.8rem;'
             f'color:#5B6B8C">Hybrid similarity indicator P · threshold {f.threshold:.2f}</span></div></div>')
    comps = list(f.components.items())
    for col, key, (name, v), wt in zip((m1, m2, m3), "ECS", comps, f.weights_used):
        with col:
            label = {"E": "Entity matching", "C": "Citation similarity", "S": "Semantic similarity"}[key]
            if v is None:
                html(metric_card(label, "n/a", "signal unavailable for these documents", COLORS[key], 0))
            else:
                html(metric_card(label, f"{v:.2f}", f"weight {wt:.2f} · contributes {wt * v:.3f}",
                                 COLORS[key], v))
    st.write("")
    e, c, s = r.entity, r.citation, r.semantic
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        html(metric_card("Entities extracted", f"{r.n_entities_a} / {r.n_entities_b}",
                         "mentions in A / B", small=True))
    with k2:
        html(metric_card("Common entities", str(e.n_common), "unique, shared by A and B", small=True))
    with k3:
        html(metric_card("Citation patterns", str(c.n_patterns),
                         f"{c.n_citations_a}/{c.n_citations_b} citations · {c.n_shared_sources} shared sources",
                         small=True))
    with k4:
        html(metric_card("Related passage pairs", str(s.n_related_pairs),
                         f"cosine ≥ {s.threshold:.2f}", small=True))
    with k5:
        html(metric_card("Threshold → category", f"{f.threshold:.2f}",
                         "above threshold" if f.flagged else "below threshold", small=True))
    st.write("")

    tabs = st.tabs(["Overview", "Matched Passages", "Entity Analysis", "Citation Analysis",
                    "Methodology and Limitations"])
    with tabs[0]:
        tab_overview(r)
    with tabs[1]:
        tab_passages(r)
    with tabs[2]:
        tab_entities(r)
    with tabs[3]:
        tab_citations(r)
    with tabs[4]:
        render_methodology(r)


def _pc():
    try:
        import inspect
        if "width" in inspect.signature(st.plotly_chart).parameters:
            return {"width": "stretch", "config": {"displayModeBar": False}}
    except Exception:
        pass
    return {"use_container_width": True, "config": {"displayModeBar": False}}


def tab_overview(r: AnalysisResult):
    f = r.fusion
    left, right = st.columns([3, 2], gap="large")
    with left:
        names = ["Entity (E)", "Citation (C)", "Semantic (S)"]
        vals = [f.components[n] for n in names]
        fig = go.Figure(go.Bar(
            x=[v if v is not None else 0 for v in vals], y=["Entity", "Citation", "Semantic"], orientation="h",
            marker_color=[COLORS["E"], COLORS["C"], COLORS["S"]],
            text=[fmt(v) for v in vals], textposition="outside", cliponaxis=False))
        fig.update_xaxes(range=[0, 1.1], title="Component score (0-1)")
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(title="Component scores")
        st.plotly_chart(style_fig(fig, 250), key="comp_bar", **_pc())

        fig2 = go.Figure()
        for n, key in zip(names, "ECS"):
            fig2.add_trace(go.Bar(x=[f.contributions[n]], y=["P"], orientation="h", name=n,
                                  marker_color=COLORS[key], text=[f"{f.contributions[n]:.3f}"],
                                  textposition="inside"))
        fig2.add_vline(x=f.threshold, line_dash="dash", line_color="#0B1B3A",
                       annotation_text=f"threshold {f.threshold:.2f}", annotation_position="top")
        fig2.update_layout(barmode="stack", title="Weighted contributions to P")
        fig2.update_xaxes(range=[0, max(1.0, f.score + 0.05)])
        st.plotly_chart(style_fig(fig2, 190), key="contrib", **_pc())
    with right:
        html('<div class="pg-card"><h4>How the combined score is calculated</h4>'
             '<p>Each detector produces an independent score on a 0-1 scale. They are combined as</p>'
             '<div class="pg-formula">P = w<sub>E</sub>·E + w<sub>C</sub>·C + w<sub>S</sub>·S</div>'
             '<p>with non-negative weights normalised to sum to 1. P is compared with the configured '
             'threshold to give a <b>similarity category</b> - not a verdict.</p></div>')
        st.write("")
        st.code(f.explanation, language=None)
        wt = pd.DataFrame({
            "Signal": ["Entity (E)", "Citation (C)", "Semantic (S)"],
            "Requested weight": [round(x, 3) for x in f.weights_requested],
            "Weight used": [round(x, 3) for x in f.weights_used],
            "Score": [fmt(v, 3) for v in f.components.values()],
        })
        stretch(st.dataframe, wt, hide_index=True)
        st.markdown("**Documents**")
        dd = pd.DataFrame([
            ["Words", r.doc_a.words, r.doc_b.words], ["Sentences", r.doc_a.sentences, r.doc_b.sentences],
            ["Paragraphs", r.doc_a.paragraphs, r.doc_b.paragraphs],
            ["Reference section found", "yes" if r.doc_a.has_reference_section else "no",
             "yes" if r.doc_b.has_reference_section else "no"],
        ], columns=["", "Document A", "Document B"]).astype(str)
        stretch(st.dataframe, dd, hide_index=True)
    if r.warnings:
        with st.expander(f"Notes and warnings ({len(r.warnings)})"):
            for w in r.warnings:
                st.markdown(f"- {w}")
    html(note("A high score means the documents share entities, citations or meaning. It does "
              "<b>not</b> prove plagiarism - shared literature, standard terminology and quotation "
              "also raise scores. Human review is required."))


def tab_passages(r: AnalysisResult):
    s = r.semantic
    if not s.available:
        st.info(s.note or "Passage comparison unavailable.")
        return
    a, b, c, d = st.columns(4)
    a.metric("Related pairs", s.n_related_pairs)
    b.metric("Lexical (near-verbatim)", s.n_lexical)
    c.metric("Semantic (paraphrase-like)", s.n_semantic)
    d.metric("Coverage of Document A", f"{s.coverage_a:.0%}")
    if s.is_fallback:
        html(note(f"Backend: <b>{s.backend}</b>. This lexical fallback is not a transformer model.", "warn"))
    else:
        st.caption(f"Backend: {s.backend} · {s.n_chunks_a} / {s.n_chunks_b} passages embedded (A / B)")
    st.write("")
    x, y, z, w = st.columns([1.3, 1.6, 1.3, 1])
    order = x.selectbox("Sort by", ["Similarity (high → low)", "Similarity (low → high)",
                                    "Position in Document A"])
    kinds = y.multiselect("Show", ["lexical", "semantic", "weak"], default=["lexical", "semantic", "weak"],
                          format_func=lambda k: {"lexical": "Lexical match", "semantic": "Semantic match",
                                                 "weak": "Below threshold"}[k])
    minsim = z.slider("Min. similarity", 0.0, 1.0, 0.0, 0.05)
    expand_all = w.toggle("Expand all", value=False)
    pairs = [p for p in s.pairs if p.match_type in kinds and p.similarity >= minsim]
    if order.startswith("Similarity (high"):
        pairs.sort(key=lambda p: -p.similarity)
    elif order.startswith("Similarity (low"):
        pairs.sort(key=lambda p: p.similarity)
    else:
        pairs.sort(key=lambda p: p.sent_range_a[0])
    if not pairs:
        st.info("No passage pairs match the current filters.")
    label = {"lexical": "Lexical", "semantic": "Semantic", "weak": "Below threshold"}
    for i, p in enumerate(pairs, 1):
        with st.expander(f"#{i}  ·  similarity {p.similarity:.2f}  ·  {label[p.match_type]}",
                         expanded=expand_all or (i == 1)):
            ha, hb = highlight_pair(p.text_a, p.text_b)
            ca, cb = st.columns(2)
            ca.markdown(f'<div class="pg-pass"><div class="hd">Document A</div>{ha}</div>', unsafe_allow_html=True)
            cb.markdown(f'<div class="pg-pass"><div class="hd">Document B</div>{hb}</div>', unsafe_allow_html=True)
            kind = {"lexical": "bad", "semantic": "info", "weak": "ok"}[p.match_type]
            st.markdown(chip(label[p.match_type] + " match" if p.match_type != "weak" else "Context only", kind)
                        + f' &nbsp; <span style="color:#5B6B8C;font-size:.85rem">cosine {p.similarity:.3f} · '
                          f'word overlap {p.lexical_jaccard:.0%} · {len(p.shared_words)} shared content words</span>',
                        unsafe_allow_html=True)
            st.caption("Why selected: " + p.reason)
    st.caption("A highlighted pair is a candidate for human review - high similarity alone does not establish "
               "that a passage is plagiarised (it may be quoted, cited or common phrasing).")


def tab_entities(r: AnalysisResult):
    e = r.entity
    if not e.available:
        st.info(e.note)
    k = st.columns(5)
    k[0].metric("Unique entities A", e.n_unique_a)
    k[1].metric("Unique entities B", e.n_unique_b)
    k[2].metric("Common entities", e.n_common)
    k[3].metric("Weighted Jaccard", f"{e.weighted_jaccard:.2f}")
    k[4].metric("Contextual support", f"{e.support_ratio:.0%}")
    st.caption(f"Entity score E = (0.5·Jaccard + 0.5·containment of A = {e.containment_a:.2f}) × "
               f"(0.5 + 0.5·support) = **{e.score:.3f}**")
    types = sorted(set(e.type_counts_a) | set(e.type_counts_b))
    if types:
        fig = go.Figure()
        for name, d, col in (("Document A", e.type_counts_a, "#2F6FED"), ("Document B", e.type_counts_b, "#8FB0F5"),
                             ("Common", e.type_counts_common, "#0B1B3A")):
            fig.add_trace(go.Bar(x=types, y=[d.get(t, 0) for t in types], name=name, marker_color=col))
        fig.update_layout(barmode="group", title="Unique entities by type")
        st.plotly_chart(style_fig(fig, 280), key="ent_types", **_pc())
    if e.matches:
        tf = st.multiselect("Filter by type", sorted({m.label for m in e.matches}),
                            default=sorted({m.label for m in e.matches}))
        only_sup = st.checkbox("Only entities with supporting context", value=False)
        rows = [{
            "Type": m.label, "Entity (A)": m.text_a, "Entity (B)": m.text_b, "Count A": m.count_a,
            "Count B": m.count_b, "Context overlap": m.context_overlap,
            "Supported": "✓" if m.supported else "weak", "Context in A": m.context_a, "Context in B": m.context_b,
        } for m in e.matches if m.label in tf and (m.supported or not only_sup)]
        stretch(st.dataframe, pd.DataFrame(rows), hide_index=True,
                column_config={"Context overlap": st.column_config.ProgressColumn(
                    "Context overlap", min_value=0, max_value=1, format="%.2f"),
                    "Context in A": st.column_config.TextColumn(width="large"),
                    "Context in B": st.column_config.TextColumn(width="large")})
    else:
        st.info("No shared entities were found.")
    html(note("Sharing an entity is <b>not</b> evidence of copying by itself: types are weighted (dates and "
              "places count less), ubiquitous entities are ignored, and an entity only counts fully when "
              "its surrounding sentences also share vocabulary."))


def tab_citations(r: AnalysisResult):
    c: CitationMatchResult = r.citation
    if not c.available:
        st.info(c.note)
        for w in c.warnings:
            st.warning(w)
        return
    cols = st.columns(5)
    for col, (lbl, v) in zip(cols, [("LCCS", c.lccs_score), ("Citation tiling", c.gct_score),
                                    ("CPA-inspired", c.cpa_score), ("Source overlap", c.overlap_score),
                                    ("Citation score C", c.score)]):
        col.metric(lbl, fmt(v))
    if c.note:
        st.caption(c.note)
    if c.heuristic_only:
        html(note("<b>Heuristic matching only.</b> The matches rest on bare citation numbers without "
                  "resolvable reference entries. Numbers from two unrelated documents do not necessarily "
                  "refer to the same source, so treat this as weak evidence.", "warn"))
    for w in c.warnings:
        if not c.heuristic_only or "HEURISTIC" not in w:
            st.warning(w)
    st.markdown(f"Citations detected: **A = {c.n_citations_a}**, **B = {c.n_citations_b}** · distinct sources: "
                f"A = {c.n_sources_a}, B = {c.n_sources_b} · shared sources: **{c.n_shared_sources}** · "
                f"reference entries parsed: A = {len(r.cit_data_a.references)}, B = {len(r.cit_data_b.references)}")

    # positions chart
    fig = go.Figure()
    for lbl, pos, y in (("Document A", c.positions_a, 1), ("Document B", c.positions_b, 0)):
        for shared, col, name in ((True, "#0F9D8F", "shared source"), (False, "#B8C4DD", "not shared")):
            xs = [i + 1 for i, s in pos if s == shared]
            fig.add_trace(go.Scatter(x=xs, y=[y] * len(xs), mode="markers", name=f"{name}",
                                     legendgroup=name, showlegend=(y == 1),
                                     marker=dict(size=14, color=col, line=dict(color="white", width=1))))
    fig.update_yaxes(tickvals=[0, 1], ticktext=["Document B", "Document A"], range=[-0.6, 1.6])
    fig.update_xaxes(title="Order of citation in document (consecutive duplicates collapsed)", dtick=1)
    fig.update_layout(title="Citation sequence - shared sources highlighted")
    st.plotly_chart(style_fig(fig, 230), key="cit_positions", **_pc())

    t1, t2, t3 = st.tabs(["Shared sources", "Sequence / tiling evidence", "Co-citation proximity"])
    with t1:
        if c.shared_sources:
            stretch(st.dataframe, pd.DataFrame([{
                "Source (as cited in A)": s.display_a, "As cited in B": s.display_b,
                "Evidence": s.basis, "Cites in A": s.count_a, "Cites in B": s.count_b}
                for s in c.shared_sources]), hide_index=True)
            st.caption("Evidence: strong = shared DOI or title · metadata = first author + year · "
                       "heuristic = bare citation number only.")
        else:
            st.info("No shared sources were identified.")
    with t2:
        st.markdown(f"**LCCS length:** {c.lccs_len} shared sources in the same order "
                    f"(weighted {c.lccs_weighted:.2f})")
        if c.lccs_pairs:
            stretch(st.dataframe, pd.DataFrame(c.lccs_pairs, columns=["#", "Document A", "Document B"]),
                    hide_index=True)
        if c.tiles:
            st.markdown("**Greedy citation tiles (contiguous runs of ≥ 2 shared sources)**")
            stretch(st.dataframe, pd.DataFrame([{
                "Length": t["length"], "Start in A": t["pos_a"], "Start in B": t["pos_b"],
                "Sources": " → ".join(t["sources"])} for t in c.tiles]), hide_index=True)
        if not c.lccs_pairs and not c.tiles:
            st.info("No common citation sequence.")
    with t3:
        if c.cpa_pairs:
            stretch(st.dataframe, pd.DataFrame(c.cpa_pairs), hide_index=True)
            st.caption("Proximity: 1.0 = same sentence, 0.5 = same paragraph, 0.25 = adjacent paragraph.")
        else:
            st.info("No pair of shared sources is co-cited in both documents.")
    with st.expander("Parsed reference lists"):
        for lbl, cd in (("Document A", r.cit_data_a), ("Document B", r.cit_data_b)):
            st.markdown(f"**{lbl}** - {len(cd.references)} entries" + ("" if cd.has_reference_list
                                                                    else " (no reference list detected)"))
            if cd.references:
                stretch(st.dataframe, pd.DataFrame([{
                    "No.": x.number, "First author": x.first_author, "Year": x.year, "DOI": x.doi,
                    "Title": x.title} for x in cd.references]), hide_index=True)


def render_methodology(r: AnalysisResult | None):
    st.markdown("### Methodology")
    for title, body in METHODOLOGY:
        html(f'<div class="pg-card" style="margin-bottom:.6rem"><h4>{title}</h4><p>{body}</p></div>')
    st.markdown("### Limitations")
    for item in LIMITATIONS:
        st.markdown(f"- {item}")
    if r is not None:
        st.markdown("### Scoring configuration used")
        stretch(st.dataframe, pd.DataFrame([{"Parameter": k, "Value": str(v)} for k, v in r.settings.items()]),
                hide_index=True)
        st.markdown(f"**NER backend:** {r.ner_backend}  \n**Semantic backend:** {r.semantic_backend}")
    html(note(f"<b>Disclaimer.</b> {DISCLAIMER}", "warn"))


# ---- evaluation --------------------------------------------------------------
def _read_csv(name: str) -> pd.DataFrame | None:
    p = RESULTS_DIR / name
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None


def page_evaluation():
    st.title("Research Evaluation")
    st.caption("Reads result files produced by `experiments/evaluate.py` (kept separate from the document "
               "comparison pipeline). Nothing here is hard-coded - missing results are shown as unavailable.")
    meta_p = RESULTS_DIR / "run_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else None
    systems, ablation, feats = _read_csv("system_metrics.csv"), _read_csv("ablation.csv"), _read_csv("pair_features.csv")

    with st.expander("▶ Run the evaluation from here", expanded=meta is None):
        manifest = st.text_input("Manifest CSV", "data/eval_demo/manifest.csv")
        fb = st.checkbox("Allow labelled fallbacks (needed if Sentence-BERT cannot be downloaded)")
        if st.button("Run evaluation"):
            cmd = [sys.executable, "-m", "experiments.evaluate", "--manifest", manifest, "--out", str(RESULTS_DIR)]
            if fb:
                cmd.append("--allow-fallback")
            with st.spinner("Evaluating… this embeds every document pair."):
                proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
            st.code((proc.stdout + proc.stderr)[-4000:], language=None)
            if proc.returncode == 0:
                st.rerun()
        st.caption("Command line:  `python -m experiments.evaluate --manifest <manifest.csv> --out results`")

    if meta is None or systems is None:
        html(note("<b>No evaluation results available yet.</b> Run the evaluation above or from the command "
                  "line. Values are never fabricated: until you do, there is nothing to display here."))
        return

    flags = []
    if meta.get("synthetic_demo"):
        flags.append("<b>DEMO DATA:</b> the tiny synthetic set bundled for testing the pipeline. It is not a "
                     "benchmark - do not quote these numbers as research results.")
    if meta.get("semantic_is_fallback"):
        flags.append("<b>Sentence-BERT was not available in this run;</b> the semantic rows use a TF-IDF "
                     "fallback and are labelled accordingly.")
    if meta.get("ner_is_fallback"):
        flags.append("<b>spaCy was not available;</b> a regex NER fallback was used.")
    if flags:
        html(note("<br>".join(flags), "warn"))
    sc = meta.get("split_counts", {})
    st.markdown(f"**Dataset:** {meta.get('dataset')} · splits ({meta.get('split_source')}): "
                f"train {sc.get('train', 0)}, val {sc.get('val', 0)}, test {sc.get('test', 0)} pairs · "
                f"run {meta.get('timestamp')}")
    st.caption(meta.get("tuning", ""))

    st.subheader("System comparison (test split)")
    show = systems.copy()
    stretch(st.dataframe, show.round(3), hide_index=True)
    ok = systems[systems["status"] == "ok"] if "status" in systems else systems
    if len(ok):
        c1, c2 = st.columns(2)
        fig = go.Figure()
        for m, col in (("precision", "#2F6FED"), ("recall", "#0F9D8F"), ("f1", "#7C5CE6")):
            fig.add_trace(go.Bar(x=ok["system"], y=ok[m], name=m.capitalize(), marker_color=col))
        fig.update_layout(barmode="group", title="Precision / Recall / F1")
        fig.update_yaxes(range=[0, 1.05])
        c1.plotly_chart(style_fig(fig, 340), key="ev_prf", **_pc())
        fig = go.Figure()
        fig.add_trace(go.Bar(x=ok["system"], y=ok["fpr"], name="False-positive rate", marker_color="#C0392B"))
        fig.update_layout(title="False-positive rate (lower is better)")
        fig.update_yaxes(range=[0, 1.05])
        c2.plotly_chart(style_fig(fig, 340), key="ev_fpr", **_pc())
        fig = go.Figure(go.Bar(x=ok["system"], y=ok["mean_runtime_s"], marker_color="#0B1B3A"))
        fig.update_layout(title="Mean runtime per pair (seconds, log scale)")
        fig.update_yaxes(type="log")
        st.plotly_chart(style_fig(fig, 300), key="ev_rt", **_pc())
    st.subheader("Ablation study (test split)")
    if ablation is not None:
        stretch(st.dataframe, ablation.round(3), hide_index=True)
        okb = ablation[ablation.get("status", "") == "ok"] if "status" in ablation else ablation
        if len(okb):
            fig = go.Figure()
            for m, col in (("precision", "#2F6FED"), ("recall", "#0F9D8F"), ("f1", "#7C5CE6")):
                fig.add_trace(go.Bar(x=okb["variant"], y=okb[m], name=m.capitalize(), marker_color=col))
            fig.update_layout(barmode="group", title="Hybrid model with one signal removed")
            fig.update_yaxes(range=[0, 1.05])
            st.plotly_chart(style_fig(fig, 320), key="ev_abl", **_pc())
    else:
        st.info("Ablation results unavailable.")
    st.subheader("Export")
    cols = st.columns(3)
    for col, (label, df, fn) in zip(cols, (("System metrics CSV", systems, "system_metrics.csv"),
                                           ("Ablation CSV", ablation, "ablation.csv"),
                                           ("Per-pair scores CSV", feats, "pair_features.csv"))):
        if df is not None:
            col.download_button(label, df.to_csv(index=False), file_name=fn, mime="text/csv")
    html(note("Weights and thresholds were tuned on the <b>validation</b> split only; test pairs were scored "
              "once. With few pairs, differences between systems are not statistically meaningful - "
              "use a larger labelled corpus (e.g. PAN) via the manifest for real conclusions."))


def page_methodology():
    st.title("Methodology")
    render_methodology(st.session_state.result)


{"Dashboard": page_dashboard, "Compare Documents": page_compare, "Results": page_results,
 "Research Evaluation": page_evaluation, "Methodology": page_methodology}[st.session_state.page]()
