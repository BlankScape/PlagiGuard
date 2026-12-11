"""Downloadable analysis reports (TXT and PDF via ReportLab)."""
from __future__ import annotations

import io
import textwrap
from xml.sax.saxutils import escape

from .pipeline import AnalysisResult

DISCLAIMER = (
    "The scores in this report are similarity indicators computed by automated methods. They show "
    "potential textual, entity, citation or semantic overlap and do NOT independently prove "
    "plagiarism. Legitimate overlap (shared literature, standard terminology, properly quoted or "
    "cited material) also produces high scores. A qualified human reviewer must examine the "
    "documents and their context before any conclusion is drawn."
)

METHODOLOGY = [
    ("Entity matching (E)",
     "Named entities (PERSON, ORG, GPE/LOC, DATE, PRODUCT, plus heuristic technical terms) are "
     "extracted with spaCy from the body text, normalised and matched. Entity types are weighted "
     "(DATE 0.3, places 0.6, others 1.0), generic entities are ignored, smoothing penalises overlap "
     "based on very few entities, and each shared entity must also have lexically related context "
     "in both documents to count fully."),
    ("Citation matching (C)",
     "Numeric, author-year and DOI citations and reference entries are extracted. Sources are "
     "identified through DOI, title or first-author+year (never by bare citation number across "
     "documents unless flagged as heuristic). The score combines a weighted Longest Common Citation "
     "Sequence, Greedy Citation Tiling, a CPA-inspired proximity measure and the source overlap."),
    ("Semantic similarity (S)",
     "Documents are split into sentence windows and embedded (Sentence-BERT unless a labelled "
     "fallback is reported). Cosine similarity identifies non-overlapping passage pairs; S is the "
     "similarity-weighted share of Document A covered by pairs above the threshold. It is not a "
     "calibrated probability."),
    ("Fusion",
     "P = wE·E + wC·C + wS·S with non-negative weights normalised to sum to 1. If a signal is "
     "unavailable (e.g. no citations) the remaining weights are re-normalised and this is reported."),
]

LIMITATIONS = [
    "English-language academic text only; cross-lingual, source-code and figure plagiarism are out of scope.",
    "NER errors reduce entity recall; technical-term detection is heuristic.",
    "Citation matching needs identifiable citations; reference parsing is regex-based and can fail on unusual formats.",
    "Semantic similarity can flag legitimate topical overlap; it is not a probability of plagiarism.",
    "Default weights and thresholds are untuned; they must be tuned on labelled validation data.",
    "Scanned PDFs without a text layer cannot be analysed without prior OCR.",
]


def _pct(v) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def _lines(r: AnalysisResult) -> dict:
    f = r.fusion
    comps = list(f.components.items())
    return {"fusion": f, "comps": comps}


def build_txt_report(r: AnalysisResult) -> str:
    f = r.fusion
    out: list[str] = []
    w = out.append
    w("PLAGIGUARD AI - SIMILARITY ANALYSIS REPORT")
    w("=" * 60)
    w(f"Analysis time : {r.timestamp}")
    w(f"Document A    : {r.doc_a.filename}  ({r.doc_a.words} words)")
    w(f"Document B    : {r.doc_b.filename}  ({r.doc_b.words} words)")
    w(f"NER backend   : {r.ner_backend}")
    w(f"Semantic model: {r.semantic_backend}")
    w("")
    w("SCORES (similarity indicators, scale 0-1)")
    w("-" * 60)
    w(f"Hybrid score P      : {f.score:.3f}   (threshold {f.threshold:.2f})")
    w(f"Category            : {f.category}")
    for name, v in f.components.items():
        w(f"{name:<20}: {_pct(v)}")
    w(f"Calculation         : {f.explanation}")
    w("")
    w("SCORING CONFIGURATION")
    w("-" * 60)
    w("Weights used (E, C, S): " + ", ".join(f"{x:.3f}" for x in f.weights_used))
    for k, v in r.settings.items():
        w(f"  {k} = {v}")
    w("")
    w(f"MATCHED ENTITIES ({r.entity.n_common} shared; A: {r.entity.n_unique_a}, B: {r.entity.n_unique_b} unique)")
    w("-" * 60)
    for m in r.entity.matches[:40]:
        w(f"[{m.label}] {m.text_a} | {m.text_b}  (A×{m.count_a}, B×{m.count_b}, "
          f"context overlap {m.context_overlap:.2f}, {'supported' if m.supported else 'weak context'})")
    if not r.entity.matches:
        w("(none)")
    w("")
    c = r.citation
    w("CITATION MATCHING EVIDENCE")
    w("-" * 60)
    if not c.available:
        w("Citation score unavailable: " + c.note)
    else:
        w(f"Citations detected: A={c.n_citations_a}, B={c.n_citations_b}; distinct sources A={c.n_sources_a}, "
          f"B={c.n_sources_b}; shared sources={c.n_shared_sources}")
        w(f"LCCS={_pct(c.lccs_score)}  GCT={_pct(c.gct_score)}  CPA={_pct(c.cpa_score)}  "
          f"overlap={_pct(c.overlap_score)}  -> C={c.score:.3f}"
          + ("   [HEURISTIC-ONLY MATCHING]" if c.heuristic_only else ""))
        for s in c.shared_sources[:30]:
            w(f"  shared source ({s.basis}): {s.display_a}  <->  {s.display_b}")
        for pos, a, b in c.lccs_pairs[:30]:
            w(f"  LCCS #{pos}: {a}  <->  {b}")
        for t in c.tiles:
            w(f"  citation tile (len {t['length']}) at A#{t['pos_a']}/B#{t['pos_b']}: " + "; ".join(t["sources"]))
        for p in c.cpa_pairs[:15]:
            w(f"  co-cited pair: {p['source_1']} + {p['source_2']} (proximity A={p['proximity_a']}, B={p['proximity_b']})")
    w("")
    s = r.semantic
    w(f"HIGHEST-SCORING PASSAGE PAIRS ({s.n_related_pairs} above threshold {s.threshold:.2f}; {s.backend})")
    w("-" * 60)
    for i, p in enumerate(s.pairs[:10], 1):
        w(f"#{i} similarity {p.similarity:.3f} [{p.match_type}]")
        w(textwrap.fill("A: " + p.text_a, 100))
        w(textwrap.fill("B: " + p.text_b, 100))
        w("   why: " + p.reason)
        w("")
    w("METHODOLOGY")
    w("-" * 60)
    for title, body in METHODOLOGY:
        w(textwrap.fill(f"{title}: {body}", 100))
    w("")
    w("LIMITATIONS")
    w("-" * 60)
    for item in LIMITATIONS:
        w(textwrap.fill("- " + item, 100))
    if r.warnings:
        w("")
        w("WARNINGS")
        w("-" * 60)
        for item in r.warnings:
            w(textwrap.fill("! " + item, 100))
    w("")
    w("DISCLAIMER")
    w("-" * 60)
    w(textwrap.fill(DISCLAIMER, 100))
    return "\n".join(out) + "\n"


def _latin(s: str) -> str:
    """Core PDF fonts only cover Latin-1; replace anything else instead of crashing."""
    return str(s).encode("latin-1", "replace").decode("latin-1")


def build_pdf_report(r: AnalysisResult) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, KeepTogether)

    navy = colors.HexColor("#0B1B3A")
    blue = colors.HexColor("#2F6FED")
    light = colors.HexColor("#EEF3FD")

    base = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=base["BodyText"], fontSize=9, leading=12)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10.5)
    h1 = ParagraphStyle("h1", parent=base["Title"], textColor=navy, fontSize=20, alignment=0, spaceAfter=2)
    sub = ParagraphStyle("sub", parent=body, textColor=colors.HexColor("#5B6B8C"), fontSize=10)
    h2 = ParagraphStyle("h2", parent=base["Heading2"], textColor=navy, fontSize=12.5, spaceBefore=12, spaceAfter=4)
    warn = ParagraphStyle("warn", parent=body, backColor=colors.HexColor("#FFF6E5"), borderPadding=5,
                          textColor=colors.HexColor("#7A4B00"))

    def P(text, style=body):
        return Paragraph(escape(_latin(text)), style)

    def table(data, widths, header=True, font=8):
        rows = [[P(c, small) if not hasattr(c, "wrap") else c for c in row] for row in data]
        t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
        style = [
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#C9D3E8")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]
        if header:
            style += [("BACKGROUND", (0, 0), (-1, 0), light)]
        t.setStyle(TableStyle(style))
        return t

    f = r.fusion
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title="PlagiGuard AI - Similarity Analysis Report", author="PlagiGuard AI")
    W = A4[0] - 36 * mm
    s: list = []
    s.append(Paragraph("PlagiGuard AI", h1))
    s.append(P("Similarity Analysis Report - Intelligent Academic Similarity Analysis", sub))
    s.append(Spacer(1, 6))
    s.append(table([
        ["Analysis time", r.timestamp],
        ["Document A (suspicious)", f"{r.doc_a.filename} - {r.doc_a.words} words"],
        ["Document B (candidate source)", f"{r.doc_b.filename} - {r.doc_b.words} words"],
        ["NER backend", r.ner_backend],
        ["Semantic backend", r.semantic_backend],
    ], [48 * mm, W - 48 * mm], header=False))

    s.append(Paragraph("Scores", h2))
    rows = [["Signal", "Score (0-1)", "Weight used", "Contribution to P"]]
    for (name, v), wt, contrib in zip(f.components.items(), f.weights_used, f.contributions.values()):
        rows.append([name, _pct(v), f"{wt:.3f}", f"{contrib:.3f}"])
    rows.append(["Hybrid P", f"{f.score:.3f}", "1.000", f"{f.score:.3f}"])
    s.append(table(rows, [60 * mm, 35 * mm, 35 * mm, W - 130 * mm]))
    s.append(Spacer(1, 4))
    s.append(P(f"Threshold {f.threshold:.2f} -> {f.category}", body))
    s.append(P("Calculation: " + f.explanation, small))
    if r.warnings:
        s.append(Spacer(1, 4))
        for wmsg in r.warnings[:8]:
            s.append(P("Note: " + wmsg, warn))
            s.append(Spacer(1, 2))

    s.append(Paragraph("Scoring configuration", h2))
    cfg = r.settings
    s.append(table([["Parameter", "Value"]] + [[k, str(v)] for k, v in cfg.items()], [70 * mm, W - 70 * mm]))

    e = r.entity
    s.append(Paragraph(f"Matched entities ({e.n_common} shared)", h2))
    s.append(P(f"Unique entities: A={e.n_unique_a}, B={e.n_unique_b}. Weighted Jaccard {e.weighted_jaccard:.3f}, "
               f"containment of A {e.containment_a:.3f}, contextual support {e.support_ratio:.3f}.", small))
    if e.matches:
        rows = [["Type", "Entity (A / B form)", "Count A/B", "Context overlap", "Support"]]
        for m in e.matches[:30]:
            rows.append([m.label, m.text_a if m.text_a == m.text_b else f"{m.text_a} / {m.text_b}",
                         f"{m.count_a}/{m.count_b}", f"{m.context_overlap:.2f}", "yes" if m.supported else "weak"])
        s.append(table(rows, [20 * mm, W - 85 * mm, 22 * mm, 25 * mm, 18 * mm]))
    else:
        s.append(P("No shared entities.", small))

    c = r.citation
    s.append(Paragraph("Citation matching evidence", h2))
    if not c.available:
        s.append(P("Citation score unavailable: " + c.note, body))
    else:
        s.append(P(f"Citations: A={c.n_citations_a}, B={c.n_citations_b}; distinct sources A={c.n_sources_a}, "
                   f"B={c.n_sources_b}; shared={c.n_shared_sources}. LCCS={_pct(c.lccs_score)}, "
                   f"GCT={_pct(c.gct_score)}, CPA-inspired={_pct(c.cpa_score)}, overlap={_pct(c.overlap_score)} "
                   f"-> C={c.score:.3f}" + (" (heuristic-only matching)" if c.heuristic_only else ""), small))
        if c.shared_sources:
            rows = [["Shared source (Doc A form)", "Doc B form", "Evidence"]]
            for x in c.shared_sources[:25]:
                rows.append([x.display_a, x.display_b, x.basis])
            s.append(Spacer(1, 3))
            s.append(table(rows, [W * 0.42, W * 0.42, W * 0.16]))
        if c.lccs_pairs:
            s.append(Spacer(1, 3))
            s.append(P("LCCS alignment (same order in both documents): " +
                       " > ".join(a for _, a, _ in c.lccs_pairs[:20]), small))
        if c.cpa_pairs:
            s.append(P("Co-cited pairs in both documents: " +
                       "; ".join(f"{p['source_1']} + {p['source_2']}" for p in c.cpa_pairs[:8]), small))

    sm = r.semantic
    s.append(Paragraph(f"Highest-scoring passage pairs ({sm.n_related_pairs} above threshold {sm.threshold:.2f})", h2))
    for i, p in enumerate(sm.pairs[:10], 1):
        s.append(KeepTogether([
            P(f"#{i}  similarity {p.similarity:.3f}  -  {p.match_type} match", ParagraphStyle(
                "ph", parent=body, textColor=blue, fontName="Helvetica-Bold")),
            table([["A", p.text_a[:700]], ["B", p.text_b[:700]]], [8 * mm, W - 8 * mm], header=False),
            P(p.reason, small), Spacer(1, 5)]))
    if not sm.pairs:
        s.append(P("No passage pairs available.", small))

    s.append(Paragraph("Methodology", h2))
    for title, text in METHODOLOGY:
        s.append(P(f"{title}: {text}", small))
        s.append(Spacer(1, 2))
    s.append(Paragraph("Limitations", h2))
    for item in LIMITATIONS:
        s.append(P("• " + item, small))
    s.append(Spacer(1, 8))
    s.append(Table([[P("Disclaimer - human review required. " + DISCLAIMER, small)]], colWidths=[W],
                   style=TableStyle([("BOX", (0, 0), (-1, -1), 0.8, blue),
                                     ("BACKGROUND", (0, 0), (-1, -1), light),
                                     ("LEFTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 6),
                                     ("BOTTOMPADDING", (0, 0), (-1, -1), 6)])))

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#5B6B8C"))
        canvas.drawString(18 * mm, 9 * mm, "PlagiGuard AI - similarity indicators only; human review required")
        canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"Page {d.page}")
        canvas.restoreState()

    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
