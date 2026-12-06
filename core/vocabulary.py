"""Shared vocabulary: allowed entity types, relationship types and normalisers."""
from __future__ import annotations

import re

ENTITY_TYPES = (
    "Person", "Organization", "Location", "Technology",
    "Product", "Concept", "Date", "Other",
)

RELATION_TYPES = (
    "WORKS_FOR", "LOCATED_IN", "USES", "DEVELOPS", "KNOWS", "FOUNDED",
    "PART_OF", "PARTNERS_WITH", "OCCURRED_ON", "RELATED_TO",
)

_ENTITY_SYNONYMS = {
    "person": "Person", "people": "Person", "human": "Person", "individual": "Person",
    "per": "Person", "author": "Person",
    "org": "Organization", "organisation": "Organization", "organization": "Organization",
    "company": "Organization", "institution": "Organization", "university": "Organization",
    "team": "Organization", "corporation": "Organization", "agency": "Organization",
    "location": "Location", "place": "Location", "gpe": "Location", "loc": "Location",
    "city": "Location", "country": "Location", "region": "Location", "address": "Location",
    "technology": "Technology", "tech": "Technology", "tool": "Technology",
    "framework": "Technology", "library": "Technology", "language": "Technology",
    "programming language": "Technology", "software": "Technology", "platform": "Technology",
    "product": "Product", "service": "Product", "app": "Product", "application": "Product",
    "concept": "Concept", "topic": "Concept", "field": "Concept", "skill": "Concept",
    "method": "Concept", "theory": "Concept", "technique": "Concept", "idea": "Concept",
    "date": "Date", "time": "Date", "year": "Date", "period": "Date", "event date": "Date",
    "other": "Other", "misc": "Other", "miscellaneous": "Other", "event": "Other",
}

_RELATION_SYNONYMS = {
    "WORKS_AT": "WORKS_FOR", "EMPLOYED_BY": "WORKS_FOR", "EMPLOYEE_OF": "WORKS_FOR",
    "BASED_IN": "LOCATED_IN", "HEADQUARTERED_IN": "LOCATED_IN", "LOCATED_AT": "LOCATED_IN",
    "LIVES_IN": "LOCATED_IN", "SITUATED_IN": "LOCATED_IN",
    "UTILIZES": "USES", "UTILISES": "USES", "LEVERAGES": "USES", "USED": "USES",
    "CREATES": "DEVELOPS", "BUILDS": "DEVELOPS", "CREATED": "DEVELOPS", "BUILT": "DEVELOPS",
    "DEVELOPED": "DEVELOPS", "PRODUCES": "DEVELOPS", "LAUNCHED": "DEVELOPS",
    "MAINTAINS": "DEVELOPS",
    "KNOWS_ABOUT": "KNOWS", "EXPERT_IN": "KNOWS", "SPECIALIZES_IN": "KNOWS",
    "SPECIALISES_IN": "KNOWS", "SKILLED_IN": "KNOWS", "STUDIES": "KNOWS",
    "CO_FOUNDED": "FOUNDED", "ESTABLISHED": "FOUNDED", "FOUNDER_OF": "FOUNDED",
    "MEMBER_OF": "PART_OF", "SUBSIDIARY_OF": "PART_OF", "BELONGS_TO": "PART_OF",
    "COLLABORATES_WITH": "PARTNERS_WITH", "PARTNER_WITH": "PARTNERS_WITH",
    "PARTNERED_WITH": "PARTNERS_WITH",
    "HAPPENED_ON": "OCCURRED_ON", "FOUNDED_ON": "OCCURRED_ON", "FOUNDED_IN": "OCCURRED_ON",
    "LAUNCHED_ON": "OCCURRED_ON",
}


def normalize_entity_type(raw: object) -> str:
    """Map any label an LLM might return onto one of ``ENTITY_TYPES``."""
    text = re.sub(r"[_\-]+", " ", str(raw or "")).strip().lower()
    for allowed in ENTITY_TYPES:
        if text == allowed.lower():
            return allowed
    return _ENTITY_SYNONYMS.get(text, "Other")


def normalize_relation_type(raw: object) -> str | None:
    """Return a canonical relationship type, or ``None`` if it is not recognised."""
    text = re.sub(r"[\s\-]+", "_", str(raw or "").strip().upper())
    text = re.sub(r"[^A-Z_]", "", text)
    if text in RELATION_TYPES:
        return text
    return _RELATION_SYNONYMS.get(text)
