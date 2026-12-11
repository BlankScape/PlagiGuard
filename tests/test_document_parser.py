import io

import docx
import pytest
from reportlab.pdfgen import canvas

from src.config import MAX_FILE_BYTES
from src.document_parser import DocumentParseError, parse_document

LONG = "This is a sentence about plagiarism detection research. " * 5


def make_docx(text: str) -> bytes:
    d = docx.Document()
    for para in text.split("\n"):
        d.add_paragraph(para)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def make_pdf(text) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    if text:
        y = 800
        for line in text.split("\n"):
            c.drawString(50, y, line)
            y -= 14
    else:
        c.rect(50, 50, 200, 200, fill=1)  # graphic-only page, no text layer
    c.save()
    return buf.getvalue()


def test_txt_roundtrip_and_encodings():
    d = parse_document("a.txt", LONG.encode())
    assert d.word_count > 20 and d.extension == ".txt"
    d2 = parse_document("b.txt", "café résumé naïve".encode("cp1252"))
    assert "café" in d2.text and d2.warnings


def test_docx():
    d = parse_document("a.docx", make_docx(LONG + "\nSecond paragraph here."))
    assert "Second paragraph" in d.text


def test_pdf_text():
    d = parse_document("a.pdf", make_pdf("Hello PlagiGuard test line one.\nSecond line follows here."))
    assert "PlagiGuard" in d.text and d.page_count == 1


def test_scanned_pdf_warns():
    d = parse_document("scan.pdf", make_pdf(None))
    assert not d.has_text
    assert any("scanned" in w.lower() for w in d.warnings)


@pytest.mark.parametrize("name,data", [
    ("x.pdf", b"not a pdf at all"), ("x.docx", b"not a zip"), ("x.docx", b"PK\x03\x04garbage"),
])
def test_corrupt_files_raise(name, data):
    with pytest.raises(DocumentParseError):
        parse_document(name, data)


def test_validation_errors():
    with pytest.raises(DocumentParseError):
        parse_document("x.exe", b"abc")
    with pytest.raises(DocumentParseError):
        parse_document("x.txt", b"")
    with pytest.raises(DocumentParseError):
        parse_document("x.txt", b"a" * (MAX_FILE_BYTES + 1))
    with pytest.raises(DocumentParseError):
        parse_document("x.txt", b"\x00\x01\x02" * 500)


def test_empty_text_flagged():
    d = parse_document("blank.txt", b"   \n  \n")
    assert not d.has_text and d.warnings
