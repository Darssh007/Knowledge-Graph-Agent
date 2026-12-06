import json

import pytest

from core.models import Chunk, Entity
from llm.errors import LLMResponseError
from llm.groq_client import GroqClient
from relationship_extraction.llm_extractor import LLMRelationshipExtractor
from relationship_extraction.rule_based import RuleBasedRelationshipExtractor
from relationship_extraction.validation import evidence_in_text, validate_relationship_payload
from entity_extraction.rule_based import RuleBasedEntityExtractor


def triples(rels):
    return {(r.source_entity, r.relation_type, r.target_entity) for r in rels}


def run_rules(text):
    chunk = Chunk("c1", "d.txt", None, text)
    entities = RuleBasedEntityExtractor().extract(chunk)
    return RuleBasedRelationshipExtractor().extract(chunk, entities)


# --------------------------------------------------------------- rule-based
def test_core_relationship_types():
    rels = triples(run_rules(
        "Rahul Verma works for Orbit Analytics Pvt Ltd. "
        "Orbit Analytics Pvt Ltd is headquartered in Pune. "
        "Orbit Analytics Pvt Ltd uses Python. "
        "Rahul Verma knows machine learning."))
    assert ("Rahul Verma", "WORKS_FOR", "Orbit Analytics Pvt Ltd") in rels
    assert ("Orbit Analytics Pvt Ltd", "LOCATED_IN", "Pune") in rels
    assert ("Orbit Analytics Pvt Ltd", "USES", "Python") in rels
    assert ("Rahul Verma", "KNOWS", "machine learning") in rels


def test_organization_develops_product():
    rels = triples(run_rules("Orbit Analytics Pvt Ltd launched Insight Lens last year."))
    assert ("Orbit Analytics Pvt Ltd", "DEVELOPS", "Insight Lens") in rels


def test_passive_voice_direction_is_reversed():
    rels = triples(run_rules("Python is used by Orbit Analytics Pvt Ltd. The firm was founded by Dr. Priya Sharma."))
    assert ("Orbit Analytics Pvt Ltd", "USES", "Python") in rels


def test_founder_found_across_a_date():
    rels = triples(run_rules("Orbit Analytics Pvt Ltd was founded in 2015 by Dr. Priya Sharma."))
    assert ("Priya Sharma", "FOUNDED", "Orbit Analytics Pvt Ltd") in rels
    assert ("Orbit Analytics Pvt Ltd", "OCCURRED_ON", "2015") in rels


def test_coordinated_objects_and_subject_carry_over():
    rels = triples(run_rules("Orbit Analytics Pvt Ltd uses Python, Docker and Tableau. "
                             "Rahul Verma works for Orbit Analytics Pvt Ltd and specializes in machine learning."))
    assert {("Orbit Analytics Pvt Ltd", "USES", t) for t in ("Python", "Docker", "Tableau")} <= rels
    assert ("Rahul Verma", "KNOWS", "machine learning") in rels


def test_place_hierarchy():
    rels = triples(run_rules("Orbit Analytics Pvt Ltd is based in Pune, India."))
    assert ("Pune", "LOCATED_IN", "India") in rels
    assert ("Orbit Analytics Pvt Ltd", "LOCATED_IN", "Pune") in rels
    assert ("Orbit Analytics Pvt Ltd", "LOCATED_IN", "India") not in rels   # not flattened


def test_evidence_is_the_supporting_sentence():
    rels = run_rules("Orbit Analytics Pvt Ltd uses Python. Unrelated sentence here.")
    assert rels and rels[0].evidence == "Orbit Analytics Pvt Ltd uses Python."
    assert rels[0].source_document == "d.txt" and rels[0].method == "rules"


def test_no_relationship_without_a_verb_pattern():
    # two entities in one sentence but no stated relationship -> nothing is invented
    assert run_rules("Python and Pune were both mentioned in the meeting.") == []


def test_type_constraints_block_nonsense():
    # "works for" requires a Person subject
    assert run_rules("Pune works for Python.") == []


# ---------------------------------------------------------- JSON validation
TEXT = "Rahul Verma works for Orbit Analytics in Pune. The team uses Python."
ENTITIES = [
    Entity("Rahul Verma", "Person", "d.txt"), Entity("Orbit Analytics", "Organization", "d.txt"),
    Entity("Pune", "Location", "d.txt"), Entity("Python", "Technology", "d.txt"),
]
CHUNK = Chunk("c1", "d.txt", None, TEXT)


def item(**overrides):
    base = {"source": "Rahul Verma", "type": "WORKS_FOR", "target": "Orbit Analytics",
            "evidence": "Rahul Verma works for Orbit Analytics", "confidence": 0.9}
    base.update(overrides)
    return base


def test_valid_relationship_accepted():
    rels, issues = validate_relationship_payload({"relationships": [item()]}, CHUNK, ENTITIES)
    assert issues == [] and len(rels) == 1
    r = rels[0]
    assert (r.source_type, r.target_type, r.confidence, r.method) == ("Person", "Organization", 0.9, "llm")


def test_relation_synonym_is_normalised():
    rels, _ = validate_relationship_payload({"relationships": [item(type="works at")]}, CHUNK, ENTITIES)
    assert rels[0].relation_type == "WORKS_FOR"


def test_unknown_relation_type_becomes_related_to_with_note():
    rels, issues = validate_relationship_payload({"relationships": [item(type="ADMIRES")]}, CHUNK, ENTITIES)
    assert rels[0].relation_type == "RELATED_TO" and any("ADMIRES" in i for i in issues)


def test_invented_relationship_without_evidence_in_text_is_dropped():
    bad = item(evidence="Rahul Verma is the founder of Orbit Analytics")
    rels, issues = validate_relationship_payload({"relationships": [bad]}, CHUNK, ENTITIES)
    assert rels == [] and any("evidence not found" in i for i in issues)


def test_unknown_endpoint_and_self_loop_dropped():
    payload = {"relationships": [item(target="Mars Inc"), item(target="Rahul Verma")]}
    rels, issues = validate_relationship_payload(payload, CHUNK, ENTITIES)
    assert rels == [] and len(issues) == 2


def test_missing_relationship_list_rejected():
    with pytest.raises(LLMResponseError):
        validate_relationship_payload({"entities": []}, CHUNK, ENTITIES)


def test_evidence_matching_is_whitespace_and_case_tolerant():
    assert evidence_in_text("rahul   verma WORKS for\nOrbit Analytics", TEXT)
    assert not evidence_in_text("Orbit Analytics sued Rahul Verma", TEXT)


def test_llm_relationship_extractor_with_fake_groq(fake_groq):
    reply = json.dumps({"relationships": [item()]})
    client = GroqClient(None, "m", client=fake_groq([reply]))
    rels, _ = LLMRelationshipExtractor(client).extract(CHUNK, ENTITIES)
    assert triples(rels) == {("Rahul Verma", "WORKS_FOR", "Orbit Analytics")}
    prompt = client._client.calls[0]["messages"][1]["content"]
    assert "ENTITIES" in prompt and "Orbit Analytics" in prompt


def test_llm_relationship_extractor_skips_call_with_fewer_than_two_entities(fake_groq):
    fake = fake_groq(["{}"])
    client = GroqClient(None, "m", client=fake)
    assert LLMRelationshipExtractor(client).extract(CHUNK, ENTITIES[:1]) == ([], [])
    assert fake.calls == []
