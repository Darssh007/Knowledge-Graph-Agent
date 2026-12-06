import pytest

from document_processing.errors import DocumentError
from document_processing.loader import load_document, load_path, validate_upload
from document_processing.text_processing import (
    chunk_document, chunk_text, clean_text, split_sentences,
)


# ---------------------------------------------------------------- extraction
def test_txt_extraction():
    doc = load_document("notes.txt", b"Hello world.\n\nSecond paragraph.")
    assert doc.file_type == "txt" and doc.page_count == 1 and not doc.paginated
    assert "Second paragraph." in doc.full_text


def test_txt_non_utf8_encoding_is_handled():
    doc = load_document("latin.txt", "Café résumé".encode("cp1252"))
    assert "Café" in doc.full_text


def test_pdf_extraction_keeps_page_numbers(make_pdf):
    doc = load_document("two.pdf", make_pdf(["First page text", "Second page text"]))
    assert doc.file_type == "pdf" and doc.paginated and doc.page_count == 2
    assert "First page text" in doc.pages[0].text
    assert doc.pages[1].number == 2 and "Second page text" in doc.pages[1].text


def test_pdf_with_one_empty_page_warns(make_pdf):
    doc = load_document("gap.pdf", make_pdf(["Some text", ""]))
    assert any("Page 2" in w for w in doc.warnings)


def test_docx_extraction_includes_tables(make_docx):
    data = make_docx(["Intro paragraph about Acme."], table_rows=[["Name", "Role"], ["Priya", "CEO"]])
    doc = load_document("report.docx", data)
    assert doc.file_type == "docx"
    assert "Intro paragraph" in doc.full_text and "Priya | CEO" in doc.full_text


def test_load_path_reads_a_file(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("Some content here.", encoding="utf-8")
    assert load_path(path).name == "a.txt"
    with pytest.raises(DocumentError):
        load_path(tmp_path / "missing.txt")


# ------------------------------------------------------------ invalid input
def test_unsupported_extension_rejected():
    with pytest.raises(DocumentError, match="unsupported file type"):
        load_document("slides.pptx", b"data")


def test_empty_file_rejected():
    with pytest.raises(DocumentError, match="empty"):
        load_document("blank.txt", b"")


def test_oversized_file_rejected():
    with pytest.raises(DocumentError, match="limit"):
        validate_upload("big.txt", 3 * 1024 * 1024, max_size_mb=2)


def test_whitespace_only_text_rejected():
    with pytest.raises(DocumentError, match="no extractable text"):
        load_document("spaces.txt", b"   \n\n   ")


def test_corrupted_pdf_rejected():
    with pytest.raises(DocumentError, match="PDF"):
        load_document("broken.pdf", b"this is definitely not a pdf")


def test_corrupted_docx_rejected():
    with pytest.raises(DocumentError, match="DOCX"):
        load_document("broken.docx", b"PK\x03\x04 garbage")


def test_binary_file_with_txt_extension_rejected():
    with pytest.raises(DocumentError, match="binary"):
        load_document("image.txt", b"\x00\x01\x02\x03" * 100)


def test_pdf_without_text_rejected(make_pdf):
    with pytest.raises(DocumentError, match="OCR"):
        load_document("scan.pdf", make_pdf(["", ""]))


# ------------------------------------------------------------ text processing
def test_clean_text_collapses_whitespace_and_joins_wrapped_lines():
    raw = "Hello    world\r\nthis is a wrap-\nped line\n\n\n\nNew   paragraph."
    cleaned = clean_text(raw)
    assert "Hello world this is a wrapped line" in cleaned
    assert "\n\nNew paragraph." in cleaned and "   " not in cleaned


def test_sentence_splitter_protects_abbreviations():
    sentences = split_sentences("Dr. Priya Sharma founded Acme Inc. in 2015. She is the CEO.")
    assert sentences == ["Dr. Priya Sharma founded Acme Inc. in 2015.", "She is the CEO."]


def test_chunking_respects_size_and_keeps_all_text():
    text = "\n\n".join(f"Paragraph number {i} with some words in it." for i in range(30))
    chunks = chunk_text(text, 200)
    assert len(chunks) > 1 and all(len(c) <= 200 for c in chunks)
    assert "Paragraph number 29" in chunks[-1]


def test_single_huge_sentence_is_split_by_words():
    chunks = chunk_text("word " * 500, 100)
    assert all(len(c) <= 100 for c in chunks)


def test_chunks_preserve_document_and_page(make_pdf):
    doc = load_document("two.pdf", make_pdf(["Alpha text", "Beta text"]))
    chunks = chunk_document(doc, 1000)
    assert [(c.document, c.page) for c in chunks] == [("two.pdf", 1), ("two.pdf", 2)]
    assert len({c.chunk_id for c in chunks}) == 2


def test_txt_chunks_have_no_page_number():
    chunks = chunk_document(load_document("a.txt", b"One sentence."), 1000)
    assert chunks[0].page is None
