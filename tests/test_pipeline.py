import json

import pytest

from core.models import Chunk
from llm.errors import LLMAuthError, LLMUnavailableError
from llm.groq_client import GroqClient
from pipeline import ExtractionPipeline
from service import KnowledgeGraphService
from tests.conftest import SAMPLE_TEXT
import groq
import httpx

REQUEST = httpx.Request("POST", "https://api.groq.com")
LLM_ENTITIES = json.dumps({"entities": [
    {"name": "Rahul Verma", "type": "Person", "confidence": 0.95},
    {"name": "Orbit Analytics", "type": "Organization", "confidence": 0.9}]})
LLM_RELATIONS = json.dumps({"relationships": [
    {"source": "Rahul Verma", "type": "WORKS_FOR", "target": "Orbit Analytics",
     "evidence": "Rahul Verma works for Orbit Analytics", "confidence": 0.9}]})


def chunks(n=1):
    return [Chunk(f"d.txt::p1::c{i}", "d.txt", None, SAMPLE_TEXT) for i in range(1, n + 1)]


def client(fake_groq, replies):
    fake = fake_groq(replies)
    return GroqClient("k", "m", max_retries=0, client=fake, sleep=lambda s: None), fake


class ExplodingClient:
    def complete_json(self, *a, **k):
        raise AssertionError("the LLM must not be called in this mode")


def auth_error():
    return groq.AuthenticationError("bad", response=httpx.Response(401, request=REQUEST), body=None)


# ------------------------------------------------------------- no key / rules
def test_rules_mode_never_touches_the_llm(settings):
    pipe = ExtractionPipeline(settings, "rules", llm_client=ExplodingClient())
    entities = pipe.extract_entities(chunks(2))
    relations = pipe.extract_relationships(chunks(2), entities.items)
    assert entities.method_counts == {"rules": 2} and relations.method_counts == {"rules": 2}
    assert any(e.name == "Rahul Verma" for e in entities.items) and relations.items


def test_auto_mode_without_key_falls_back_and_says_why(settings):
    result = ExtractionPipeline(settings, "auto").extract_entities(chunks())
    assert result.method_counts == {"rules": 1} and result.items
    assert any("GROQ_API_KEY" in w for w in result.warnings)


def test_launch_does_not_require_a_key(settings):
    ExtractionPipeline(settings)        # constructing the pipeline must not need the key


def test_llm_mode_without_key_raises_clear_error(settings):
    with pytest.raises(LLMUnavailableError, match="GROQ_API_KEY"):
        ExtractionPipeline(settings, "llm").extract_entities(chunks())


def test_invalid_mode_rejected(settings):
    with pytest.raises(ValueError):
        ExtractionPipeline(settings, "magic")


# ------------------------------------------------------------------ LLM paths
def test_auto_mode_uses_llm_when_available(settings, fake_groq):
    c, fake = client(fake_groq, [LLM_ENTITIES, LLM_RELATIONS])
    pipe = ExtractionPipeline(settings, "auto", llm_client=c)
    entities = pipe.extract_entities(chunks())
    relations = pipe.extract_relationships(chunks(), entities.items)
    assert entities.method_counts == {"llm": 1} and {e.name for e in entities.items} == {"Rahul Verma", "Orbit Analytics"}
    assert [r.relation_type for r in relations.items] == ["WORKS_FOR"] and relations.items[0].method == "llm"
    assert len(fake.calls) == 2


def test_failing_chunk_falls_back_to_rules_in_auto_mode(settings, fake_groq):
    c, _ = client(fake_groq, ["not json"])
    result = ExtractionPipeline(settings, "auto", llm_client=c).extract_entities(chunks())
    assert result.method_counts == {"rules": 1} and result.items
    assert any("fallback" in w for w in result.warnings)


def test_fatal_error_switches_llm_off_for_the_rest_of_the_run(settings, fake_groq):
    c, fake = client(fake_groq, [auth_error()])
    result = ExtractionPipeline(settings, "auto", llm_client=c).extract_entities(chunks(5))
    assert len(fake.calls) == 1                       # not 5: no more calls after the bad key
    assert result.method_counts == {"rules": 5}
    assert any("switched off" in w for w in result.warnings)


def test_repeated_failures_trip_the_circuit_breaker(settings, fake_groq):
    c, fake = client(fake_groq, ["garbage"])
    result = ExtractionPipeline(settings, "auto", llm_client=c).extract_entities(chunks(6))
    assert len(fake.calls) == ExtractionPipeline.MAX_CONSECUTIVE_FAILURES
    assert result.method_counts == {"rules": 6}


def test_llm_mode_skips_failed_chunks_instead_of_faking_results(settings, fake_groq):
    c, _ = client(fake_groq, ["garbage"])
    result = ExtractionPipeline(settings, "llm", llm_client=c).extract_entities(chunks(2))
    assert result.items == [] and result.method_counts == {"skipped": 2}
    assert any("skipped" in w for w in result.warnings)


def test_llm_mode_raises_on_fatal_error(settings, fake_groq):
    c, _ = client(fake_groq, [auth_error()])
    with pytest.raises(LLMAuthError):
        ExtractionPipeline(settings, "llm", llm_client=c).extract_entities(chunks())


def test_validation_issues_are_reported_as_warnings(settings, fake_groq):
    reply = json.dumps({"entities": [{"name": "Atlantis Inc", "type": "Organization"}, {"name": "Pune", "type": "Location"}]})
    c, _ = client(fake_groq, [reply])
    result = ExtractionPipeline(settings, "auto", llm_client=c).extract_entities(chunks())
    assert [e.name for e in result.items] == ["Pune"]
    assert any("Atlantis Inc" in w for w in result.warnings)


def test_progress_callback(settings):
    seen = []
    ExtractionPipeline(settings, "rules").extract_entities(chunks(3), progress=lambda i, n: seen.append((i, n)))
    assert seen == [(1, 3), (2, 3), (3, 3)]


# ----------------------------------------------------------------- service
def test_service_end_to_end_offline(settings, make_pdf, make_docx):
    files = [
        ("profile.txt", SAMPLE_TEXT.encode()),
        ("report.docx", make_docx(["Rahul Verma works for Orbit Analytics Pvt Ltd in Pune."])),
        ("brief.pdf", make_pdf(["Orbit Analytics Pvt Ltd uses Python"])),
        ("bad.pdf", b"garbage"),
        ("notes.xyz", b"unsupported"),
    ]
    result = KnowledgeGraphService(settings, mode="rules").analyze(files)
    assert [d.name for d in result.documents] == ["profile.txt", "report.docx", "brief.pdf"]
    assert {n for n, _ in result.failed_documents} == {"bad.pdf", "notes.xyz"}
    assert result.kg.node_count > 5 and result.kg.edge_count >= 4
    payload = json.loads(json.dumps(result.to_dict()))          # JSON-serialisable for other modules
    assert payload["statistics"]["nodes"] == result.kg.node_count and len(payload["failed_documents"]) == 2
    # the same person from two documents is ONE node, with both sources
    node = result.kg.graph.nodes["person:rahul verma"]
    assert node["sources"] == "profile.txt; report.docx"


def test_service_with_no_valid_documents(settings):
    result = KnowledgeGraphService(settings, mode="rules").analyze([("x.exe", b"1")])
    assert result.documents == [] and result.kg.node_count == 0 and len(result.failed_documents) == 1
