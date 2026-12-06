import json

import pytest

from core.models import Chunk
from entity_extraction.llm_extractor import LLMEntityExtractor
from entity_extraction.rule_based import RuleBasedEntityExtractor
from entity_extraction.validation import clean_confidence, validate_entity_payload
from llm.errors import LLMResponseError
from llm.groq_client import GroqClient


def by_name(entities):
    return {e.name: e for e in entities}


# --------------------------------------------------------------- rule-based
def test_rule_based_finds_expected_types(chunk):
    found = by_name(RuleBasedEntityExtractor().extract(chunk))
    assert found["Priya Sharma"].entity_type == "Person"
    assert found["Rahul Verma"].entity_type == "Person"
    assert found["Orbit Analytics Pvt Ltd"].entity_type == "Organization"
    assert found["Pune"].entity_type == "Location"
    assert found["Python"].entity_type == "Technology"
    assert found["machine learning"].entity_type == "Concept"
    assert found["2015"].entity_type == "Date"


def test_rule_based_records_source_context_and_confidence(chunk):
    entity = by_name(RuleBasedEntityExtractor().extract(chunk))["Pune"]
    assert entity.source_document == "sample.txt" and entity.chunk_id == chunk.chunk_id
    assert "headquartered in Pune" in entity.description
    assert 0 < entity.confidence <= 1 and entity.method == "rules"


def test_rule_based_does_not_invent_entities():
    chunk = Chunk("c", "d.txt", None, "the quick brown fox jumps over the lazy dog.")
    assert RuleBasedEntityExtractor().extract(chunk) == []


def test_rule_based_full_dates():
    chunk = Chunk("c", "d.txt", None, "The pilot ran on 12 March 2023 and ended on 2023-05-01.")
    dates = [e.name for e in RuleBasedEntityExtractor().extract(chunk) if e.entity_type == "Date"]
    assert "12 March 2023" in dates and "2023-05-01" in dates


def test_rule_based_title_and_role_clues():
    chunk = Chunk("c", "d.txt", None, "Dr. Meera Nair met CTO Karan Mehta.")
    persons = {e.name for e in RuleBasedEntityExtractor().extract(chunk) if e.entity_type == "Person"}
    assert persons == {"Meera Nair", "Karan Mehta"}


def test_rule_based_short_form_of_company_name():
    chunk = Chunk("c", "d.txt", None, "Orbit Analytics Pvt Ltd grew fast. Later Orbit Analytics hired more staff.")
    orgs = {e.name for e in RuleBasedEntityExtractor().extract(chunk) if e.entity_type == "Organization"}
    assert {"Orbit Analytics Pvt Ltd", "Orbit Analytics"} <= orgs


# ------------------------------------------------------------ JSON validation
def test_valid_llm_payload_is_converted(chunk):
    payload = {"entities": [
        {"name": "Pune", "type": "city", "description": "HQ city", "confidence": 0.93},
        {"name": "python", "type": "TECH", "confidence": "0.8"},
    ]}
    entities, issues = validate_entity_payload(payload, chunk)
    assert issues == []
    assert [(e.name, e.entity_type, e.confidence) for e in entities] == [("Pune", "Location", 0.93), ("python", "Technology", 0.8)]
    assert all(e.method == "llm" and e.source_document == "sample.txt" for e in entities)


def test_hallucinated_entity_is_dropped(chunk):
    payload = {"entities": [{"name": "Zebra Corp", "type": "Organization"}, {"name": "Pune", "type": "Location"}]}
    entities, issues = validate_entity_payload(payload, chunk)
    assert [e.name for e in entities] == ["Pune"]
    assert any("Zebra Corp" in i and "not found" in i for i in issues)


@pytest.mark.parametrize("payload", [{}, {"entities": "nope"}, {"entities": None}, []])
def test_payload_without_entity_list_is_rejected(payload, chunk):
    with pytest.raises(LLMResponseError):
        validate_entity_payload(payload, chunk)


def test_malformed_items_are_skipped_not_fatal(chunk):
    payload = {"entities": ["Pune", {"type": "Location"}, {"name": "x" * 500}, {"name": "Pune", "type": "Location"}]}
    entities, issues = validate_entity_payload(payload, chunk)
    assert [e.name for e in entities] == ["Pune"] and len(issues) == 3


def test_unknown_type_becomes_other_and_duplicates_collapse(chunk):
    payload = {"entities": [{"name": "Pune", "type": "spaceship"}, {"name": "pune", "type": "other"}]}
    entities, _ = validate_entity_payload(payload, chunk)
    assert len(entities) == 1 and entities[0].entity_type == "Other"


@pytest.mark.parametrize("raw,expected", [(0.5, 0.5), (7, 1.0), (-3, 0.0), ("0.25", 0.25), ("high", None), (None, None), (True, None)])
def test_confidence_cleaning(raw, expected):
    assert clean_confidence(raw) == expected


# ------------------------------------------------------------------ LLM path
def test_llm_extractor_with_fake_groq(chunk, fake_groq):
    reply = json.dumps({"entities": [{"name": "Rahul Verma", "type": "Person", "description": "works at Orbit", "confidence": 0.9}]})
    client = GroqClient(None, "test-model", client=fake_groq([reply]))
    entities, issues = LLMEntityExtractor(client).extract(chunk)
    assert [e.name for e in entities] == ["Rahul Verma"] and issues == []
    call = client._client.calls[0]
    assert call["model"] == "test-model" and call["response_format"] == {"type": "json_object"}
    assert "Rahul Verma works for" in call["messages"][1]["content"]


def test_system_prompt_can_be_overridden_for_prompt_evaluation(chunk, fake_groq):
    client = GroqClient(None, "m", client=fake_groq([json.dumps({"entities": []})]))
    LLMEntityExtractor(client, system_prompt="MY CUSTOM PROMPT").extract(chunk)
    assert client._client.calls[0]["messages"][0]["content"] == "MY CUSTOM PROMPT"
