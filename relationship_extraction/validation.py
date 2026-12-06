"""Validation of LLM relationship output (anti-hallucination checks)."""
from __future__ import annotations

from difflib import SequenceMatcher

from core.models import Chunk, Entity, Relationship
from core.vocabulary import normalize_relation_type
from document_processing.text_processing import split_sentences
from entity_extraction.validation import clean_confidence, normalize_space
from llm.errors import LLMResponseError

MAX_EVIDENCE_LENGTH = 500


def evidence_in_text(evidence: str, chunk_text: str, threshold: float = 0.85) -> bool:
    """True when ``evidence`` is (almost) a verbatim part of the chunk text."""
    needle = normalize_space(evidence).lower()
    haystack = normalize_space(chunk_text).lower()
    if not needle:
        return False
    if needle in haystack:
        return True
    return any(
        SequenceMatcher(None, needle, normalize_space(s).lower()).ratio() >= threshold
        for s in split_sentences(chunk_text)
    )


def validate_relationship_payload(
    payload: dict, chunk: Chunk, entities: list[Entity], method: str = "llm",
) -> tuple[list[Relationship], list[str]]:
    """Convert an LLM payload into ``Relationship`` objects.

    A relationship is kept only if both endpoints are known entities, the
    evidence really occurs in the source text, and source != target.
    """
    items = payload.get("relationships") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise LLMResponseError("The JSON response has no 'relationships' list.")
    known: dict[str, Entity] = {}
    for entity in entities:
        known.setdefault(entity.name.lower(), entity)
    relationships: list[Relationship] = []
    issues: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            issues.append(f"Relationship #{index} ignored: not an object.")
            continue
        source = known.get(normalize_space(str(item.get("source") or "")).lower())
        target = known.get(normalize_space(str(item.get("target") or "")).lower())
        if source is None or target is None:
            issues.append(f"Relationship #{index} ignored: endpoint is not a known entity.")
            continue
        if source.name.lower() == target.name.lower():
            issues.append(f"Relationship #{index} ignored: source equals target.")
            continue
        evidence = normalize_space(str(item.get("evidence") or ""))[:MAX_EVIDENCE_LENGTH]
        if not evidence_in_text(evidence, chunk.text):
            issues.append(f"Relationship '{source.name} -> {target.name}' ignored: evidence not found in the text.")
            continue
        relation = normalize_relation_type(item.get("type") or item.get("relation"))
        if relation is None:
            issues.append(f"Relationship type '{item.get('type')}' is not recognised; stored as RELATED_TO.")
            relation = "RELATED_TO"
        key = (source.name.lower(), relation, target.name.lower())
        if key in seen:
            continue
        seen.add(key)
        relationships.append(Relationship(
            source_entity=source.name, source_type=source.entity_type, relation_type=relation,
            target_entity=target.name, target_type=target.entity_type, evidence=evidence,
            source_document=chunk.document, confidence=clean_confidence(item.get("confidence")),
            page=chunk.page, chunk_id=chunk.chunk_id, method=method,
        ))
    return relationships, issues
