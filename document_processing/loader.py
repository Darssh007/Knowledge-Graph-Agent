"""Load PDF, DOCX and TXT documents into :class:`core.models.Document` objects."""
from __future__ import annotations

import io
from pathlib import Path

from config.settings import SUPPORTED_EXTENSIONS
from core.models import Document, Page
from document_processing.errors import DocumentError
from document_processing.text_processing import clean_text


def validate_upload(filename: str, size_bytes: int, max_size_mb: float = 10) -> str:
    """Check name, type and size.  Returns the lower-case extension without a dot."""
    if not filename or not filename.strip():
        raise DocumentError("The file has no name.")
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(SUPPORTED_EXTENSIONS)
        raise DocumentError(f"'{filename}': unsupported file type '{ext or 'none'}'. Allowed: {allowed}.")
    if size_bytes <= 0:
        raise DocumentError(f"'{filename}' is empty.")
    if size_bytes > max_size_mb * 1024 * 1024:
        raise DocumentError(f"'{filename}' is {size_bytes / 1024 / 1024:.1f} MB; the limit is {max_size_mb:g} MB.")
    return ext.lstrip(".")


def _read_pdf(name: str, data: bytes) -> tuple[list[Page], list[str]]:
    from pypdf import PdfReader
    warnings: list[str] = []
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError(f"'{name}' is password-protected and cannot be read.")
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if not text:
                warnings.append(f"Page {number} has no extractable text (it may be a scanned image).")
            pages.append(Page(number, text))
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"'{name}' could not be read as a PDF ({type(exc).__name__}). It may be corrupted.") from exc
    return pages, warnings


def _read_docx(name: str, data: bytes) -> tuple[list[Page], list[str]]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    try:
        document = docx.Document(io.BytesIO(data))
        blocks: list[str] = []
        for item in document.iter_inner_content():
            if isinstance(item, Paragraph):
                if item.text.strip():
                    blocks.append(item.text)
            elif isinstance(item, Table):
                for row in item.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        blocks.append(" | ".join(cells))
    except Exception as exc:
        raise DocumentError(f"'{name}' could not be read as a DOCX file ({type(exc).__name__}). It may be corrupted.") from exc
    return [Page(1, clean_text("\n\n".join(blocks)))], []


def _read_txt(name: str, data: bytes) -> tuple[list[Page], list[str]]:
    if b"\x00" in data[:2048]:
        raise DocumentError(f"'{name}' does not look like a text file (binary content).")
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return [Page(1, clean_text(data.decode(encoding)))], []
        except UnicodeDecodeError:
            continue
    raise DocumentError(f"'{name}' could not be decoded as text.")  # pragma: no cover


_READERS = {"pdf": _read_pdf, "docx": _read_docx, "txt": _read_txt}


def load_document(filename: str, data: bytes, max_size_mb: float = 10) -> Document:
    """Validate and read one document.  Raises :class:`DocumentError` on any problem."""
    ext = validate_upload(filename, len(data), max_size_mb)
    pages, warnings = _READERS[ext](filename, data)
    document = Document(
        name=filename, file_type=ext, pages=pages, size_bytes=len(data),
        paginated=(ext == "pdf"), warnings=warnings,
    )
    if not document.char_count:
        hint = " Scanned PDFs need OCR, which is not supported." if ext == "pdf" else ""
        raise DocumentError(f"'{filename}' contains no extractable text.{hint}")
    return document


def load_path(path: str | Path, max_size_mb: float = 10) -> Document:
    """Convenience wrapper that reads a file from disk."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise DocumentError(f"'{path.name}' could not be opened: {exc.strerror or exc}") from exc
    return load_document(path.name, data, max_size_mb)
