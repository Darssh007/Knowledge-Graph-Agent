"""Plain data classes shared by every module (no logic, easy to serialise)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Page:
    """One page of a document (DOCX/TXT files are treated as a single page)."""
    number: int
    text: str


@dataclass
class Document:
    """A successfully loaded document with cleaned text."""
    name: str
    file_type: str            # "pdf" | "docx" | "txt"
    pages: list[Page]
    size_bytes: int
    paginated: bool = False   # True only when page numbers are meaningful (PDF)
    warnings: list[str] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text)

    @property
    def char_count(self) -> int:
        return sum(len(p.text) for p in self.pages)

    @property
    def page_count(self) -> int:
        return len(self.pages)


@dataclass
class Chunk:
    """A manageable piece of a document that keeps its source information."""
    chunk_id: str
    document: str
    page: int | None
    text: str


@dataclass
class Entity:
    """One entity mention extracted from one chunk."""
    name: str
    entity_type: str
    source_document: str
    description: str = ""
    confidence: float | None = None
    page: int | None = None
    chunk_id: str = ""
    method: str = "rules"     # "llm" | "rules"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Relationship:
    """A directed, evidence-backed relationship between two entity mentions."""
    source_entity: str
    source_type: str
    relation_type: str
    target_entity: str
    target_type: str
    evidence: str
    source_document: str
    confidence: float | None = None
    page: int | None = None
    chunk_id: str = ""
    method: str = "rules"

    def to_dict(self) -> dict:
        return asdict(self)
