import pytest

from src.config import AnalysisSettings
from src.document_parser import ParsedDocument, parse_document
from src.ner_extractor import ModelUnavailableError, NERBackend, load_ner_backend
from src.pipeline import AnalysisError, analyze
from src.report_generator import build_pdf_report, build_txt_report
from src.semantic_matcher import SemanticBackend
from tests.helpers import PARAPHRASE, SOURCE, UNRELATED, fake_encoder

SEM = SemanticBackend("test double", False, encoder=fake_encoder)


def doc(name, text):
    return parse_document(name, text.encode())


@pytest.fixture(scope="module")
def ner():
    try:
        return load_ner_backend(False)
    except ModelUnavailableError:
        return NERBackend("regex fallback (test)", True)


def test_end_to_end_ordering(ner):
    st = AnalysisSettings(chunk_sentences=1)
    close = analyze(doc("a.txt", SOURCE), doc("b.txt", PARAPHRASE), st, ner, SEM)
    far = analyze(doc("a.txt", SOURCE), doc("c.txt", UNRELATED), st, ner, SEM)
    assert close.fusion.score > far.fusion.score
    assert 0 <= close.fusion.score <= 1 and close.timings["total"] > 0
    assert close.entity.n_common > far.entity.n_common


def test_reports(ner):
    r = analyze(doc("a.txt", SOURCE), doc("b.txt", PARAPHRASE), AnalysisSettings(chunk_sentences=1), ner, SEM)
    txt, pdf = build_txt_report(r), build_pdf_report(r)
    assert "DISCLAIMER" in txt and "a.txt" in txt and "Hybrid score" in txt
    assert pdf.startswith(b"%PDF") and len(pdf) > 3000


def test_report_survives_non_latin_text(ner):
    a = SOURCE.replace("Transformer", "Transformer 变换器 café")
    r = analyze(doc("a.txt", a), doc("b.txt", PARAPHRASE), AnalysisSettings(chunk_sentences=1), ner, SEM)
    assert build_pdf_report(r).startswith(b"%PDF")


def test_empty_or_short_documents_rejected(ner):
    with pytest.raises(AnalysisError):
        analyze(doc("a.txt", "too short"), doc("b.txt", SOURCE), AnalysisSettings(), ner, SEM)
    empty = ParsedDocument("e.pdf", ".pdf", 100, "", 1, ["No extractable text found."])
    with pytest.raises(AnalysisError, match="scanned"):
        analyze(empty, doc("b.txt", SOURCE), AnalysisSettings(), ner, SEM)


def test_no_citations_gives_unavailable_signal(ner):
    plain = "Neural networks learn representations from data. " * 8
    r = analyze(doc("a.txt", plain), doc("b.txt", plain), AnalysisSettings(), ner, SEM)
    assert not r.citation.available and "Citation (C)" in r.fusion.unavailable


def test_history_stores_no_text(tmp_path, ner):
    from src import database
    r = analyze(doc("a.txt", SOURCE), doc("b.txt", PARAPHRASE), AnalysisSettings(chunk_sentences=1), ner, SEM)
    db = tmp_path / "h.db"
    database.add_analysis(r, db)
    rows = database.recent(5, db)
    assert rows and rows[0]["file_a"] == "a.txt" and "Vaswani" not in str(rows)
