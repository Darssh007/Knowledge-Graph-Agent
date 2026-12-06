"""Shared fixtures.  Nothing here needs a network connection or a Groq API key."""
from __future__ import annotations

import io
from types import SimpleNamespace

import docx
import pytest
from reportlab.pdfgen import canvas

from config.settings import Settings
from core.models import Chunk

SAMPLE_TEXT = (
    "Orbit Analytics Pvt Ltd is a data company headquartered in Pune, India. "
    "Orbit Analytics was founded in 2015 by Dr. Priya Sharma, the CEO of the company.\n\n"
    "Rahul Verma works for Orbit Analytics and specializes in machine learning. "
    "The team uses Python and Docker."
)


@pytest.fixture
def settings() -> Settings:
    """Settings without an API key, independent of the developer's .env file."""
    return Settings(groq_api_key=None)


@pytest.fixture
def keyed_settings() -> Settings:
    return Settings(groq_api_key="test-key-not-real")


@pytest.fixture
def chunk() -> Chunk:
    return Chunk(chunk_id="sample.txt::p1::c1", document="sample.txt", page=None, text=SAMPLE_TEXT)


@pytest.fixture
def make_pdf():
    def _make(pages: list[str]) -> bytes:
        buffer = io.BytesIO()
        pdf = canvas.Canvas(buffer)
        for text in pages:
            if text:
                pdf.drawString(72, 750, text)
            pdf.showPage()
        pdf.save()
        return buffer.getvalue()
    return _make


@pytest.fixture
def make_docx():
    def _make(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
        document = docx.Document()
        for text in paragraphs:
            document.add_paragraph(text)
        if table_rows:
            table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
            for r, row in enumerate(table_rows):
                for c, value in enumerate(row):
                    table.cell(r, c).text = value
        buffer = io.BytesIO()
        document.save(buffer)
        return buffer.getvalue()
    return _make


class FakeGroq:
    """Mimics ``groq.Groq``: each call to ``create`` consumes the next scripted reply.

    A reply that is an Exception is raised; a string is returned as message content.
    """

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])


@pytest.fixture
def fake_groq():
    return FakeGroq
