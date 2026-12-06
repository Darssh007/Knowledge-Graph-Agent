"""Validation of LLM entity output.  Nothing from the model is trusted blindly."""
from __future__ import annotations

import re

from core.models import Chunk, Entity
from core.vocabulary import normalize_entity_type
from llm.errors import LLMResponseError

MAX_NAME_LENGTH = 120
MAX_DESCRIPTION_LENGTH = 300


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def clean_confidence(value: object) -> float | None:
    """Return a confidence in [0, 1] or ``None`` when it is missing / not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    if number != number:  # NaN
        return None
    return round(min(1.0, max(0.0, number)), 3)


def validate_entity_payload(payload: dict, chunk: Chunk, method: str = "llm") -> tuple[list[Entity], list[str]]:
    """Turn an LLM JSON payload into ``Entity`` objects.

    Returns ``(entities, issues)``.  Invalid items are dropped and explained in
    ``issues``.  An entity must literally appear in the chunk text, which stops
    the model from inventing entities.
    """
    items = payload.get("entities") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise LLMResponseError("The JSON response has no 'entities' list.")
    haystack = normalize_space(chunk.text).lower()
    entities: list[Entity] = []
    issues: list[str] = []
    seen: set[tuple[str, str]] = set()
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            issues.append(f"Entity #{index + 1} ignored: not an object.")
            continue
        name = normalize_space(str(item.get("name") or ""))
        if not name or len(name) > MAX_NAME_LENGTH:
            issues.append(f"Entity #{index + 1} ignored: missing or too long name.")
            continue
        if name.lower() not in haystack:
            issues.append(f"Entity '{name}' ignored: not found in the source text.")
            continue
        entity_type = normalize_entity_type(item.get("type") or item.get("entity_type"))
        key = (name.lower(), entity_type)
        if key in seen:
            continue
        seen.add(key)
        entities.append(Entity(
            name=name,
            entity_type=entity_type,
            source_document=chunk.document,
            description=normalize_space(str(item.get("description") or ""))[:MAX_DESCRIPTION_LENGTH],
            confidence=clean_confidence(item.get("confidence")),
            page=chunk.page,
            chunk_id=chunk.chunk_id,
            method=method,
        ))
    return entities, issues
