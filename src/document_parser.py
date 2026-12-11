"""Document text extraction for PDF, DOCX and TXT.

Everything is parsed from in-memory bytes: nothing is written to disk, so there
are no temporary files to clean up and uploaded documents are never persisted.
"""
from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .config import ALLOWED_EXTENSIONS, MAX_FILE_BYTES


class DocumentParseError(Exception):
    """Raised when a document cannot be validated or read."""


@dataclass
class ParsedDocument:
    filename: str
    extension: str
    size_bytes: int
    text: str
    page_count: int | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    @property
    def char_count(self) -> int:
        return len(self.text)

    @property
    def has_text(self) -> bool:
        return bool(self.text.strip())


def human_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"


def validate_file(filename: str, size: int) -> str:
    """Validate extension and size. Returns the lowercase extension."""
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DocumentParseError(
            f"Unsupported file type '{ext or 'unknown'}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}."
        )
    if size <= 0:
        raise DocumentParseError("The file is empty (0 bytes).")
    if size > MAX_FILE_BYTES:
        raise DocumentParseError(
            f"File is {human_size(size)}; the limit is {human_size(MAX_FILE_BYTES)}."
        )
    return ext


_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _parse_txt(data: bytes) -> tuple[str, list[str]]:
    warnings: list[str] = []
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        encodings = ["utf-16"]
    else:
        encodings = ["utf-8-sig", "cp1252", "latin-1"]
    text = None
    for enc in encodings:
        try:
            text = data.decode(enc)
            if enc not in ("utf-8-sig", "utf-16"):
                warnings.append(f"Text was not valid UTF-8; decoded as {enc}.")
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise DocumentParseError("Could not decode the text file.")
    if text.count("\x00") > max(5, len(text) // 50):
        raise DocumentParseError("The file looks binary, not plain text.")
    return _CONTROL_RE.sub(" ", text), warnings


def _parse_docx(data: bytes) -> tuple[str, list[str]]:
    try:
        import docx  # python-docx
    except ImportError as exc:  # pragma: no cover
        raise DocumentParseError("python-docx is not installed (pip install python-docx).") from exc
    try:
        document = docx.Document(io.BytesIO(data))
    except (zipfile.BadZipFile, KeyError, ValueError, OSError) as exc:
        raise DocumentParseError("The DOCX file is corrupted or not a valid Word document.") from exc
    except Exception as exc:  # python-docx raises several package errors
        raise DocumentParseError(f"Could not open the DOCX file: {exc}") from exc

    parts: list[str] = []
    for para in document.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())
    n_tables = 0
    for table in document.tables:
        n_tables += 1
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    warnings = []
    if n_tables:
        warnings.append(f"{n_tables} table(s) were flattened to text.")
    return "\n\n".join(parts), warnings


def _import_pymupdf():
    try:
        import pymupdf  # type: ignore

        return pymupdf
    except ImportError:
        try:
            import fitz as pymupdf  # type: ignore

            return pymupdf
        except ImportError as exc:
            raise DocumentParseError("PyMuPDF is not installed (pip install pymupdf).") from exc


def _parse_pdf(data: bytes) -> tuple[str, int, list[str]]:
    pymupdf = _import_pymupdf()
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise DocumentParseError("The PDF file is corrupted or unreadable.") from exc
    try:
        if pdf.needs_pass:
            raise DocumentParseError("The PDF is password-protected; remove the password first.")
        page_count = pdf.page_count
        paragraphs: list[str] = []
        empty_pages = 0
        for page in pdf:
            try:
                blocks = page.get_text("blocks", sort=True)
            except Exception:
                blocks = []
            page_chars = 0
            for block in blocks:
                if len(block) < 7 or block[6] != 0:  # 0 = text block
                    continue
                txt = re.sub(r"-\n(?=[a-z])", "", block[4])
                txt = re.sub(r"\s*\n\s*", " ", txt).strip()
                if txt:
                    paragraphs.append(txt)
                    page_chars += len(txt)
            if page_chars < 20:
                empty_pages += 1
    finally:
        pdf.close()

    warnings: list[str] = []
    text = "\n\n".join(paragraphs)
    if page_count and empty_pages == page_count:
        warnings.append(
            "No extractable text found. This looks like a scanned (image-only) PDF; "
            "run OCR on it first (e.g. OCRmyPDF) and upload the searchable version."
        )
    elif empty_pages:
        warnings.append(
            f"{empty_pages} of {page_count} page(s) contain no extractable text (scanned images?)."
        )
    return text, page_count, warnings


def parse_document(filename: str, data: bytes) -> ParsedDocument:
    """Validate and extract text from an uploaded document."""
    ext = validate_file(filename, len(data))
    page_count = None
    if ext == ".txt":
        text, warnings = _parse_txt(data)
    elif ext == ".docx":
        text, warnings = _parse_docx(data)
    else:
        text, page_count, warnings = _parse_pdf(data)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    doc = ParsedDocument(
        filename=filename,
        extension=ext,
        size_bytes=len(data),
        text=text,
        page_count=page_count,
        warnings=warnings,
    )
    if not doc.has_text and not any("No extractable text" in w for w in warnings):
        doc.warnings.append("The document contains no readable text.")
    return doc
