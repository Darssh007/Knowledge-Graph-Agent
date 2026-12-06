"""Runs the REAL groq SDK against a local stand-in HTTP server (no internet, no real key).

This proves that the request format, retry handling and error translation work with
the actual SDK classes, not just with the hand-made fakes used elsewhere.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from config.settings import Settings
from llm.errors import LLMAuthError, LLMRateLimitError
from llm.groq_client import GroqClient
from service import KnowledgeGraphService
from tests.conftest import SAMPLE_TEXT

ENTITIES = {"entities": [
    {"name": "Rahul Verma", "type": "Person", "confidence": 0.9},
    {"name": "Orbit Analytics", "type": "Organization", "confidence": 0.9}]}
RELATIONS = {"relationships": [
    {"source": "Rahul Verma", "type": "WORKS_FOR", "target": "Orbit Analytics",
     "evidence": "Rahul Verma works for Orbit Analytics", "confidence": 0.9}]}


class Handler(BaseHTTPRequestHandler):
    script: list = []          # status codes to answer first, e.g. [429, 200]
    seen: list = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        status = Handler.script.pop(0) if Handler.script else 200
        if status != 200:
            payload = json.dumps({"error": {"message": f"scripted {status}", "type": "x"}}).encode()
            self.send_response(status)
            self.send_header("retry-after", "0")
        else:
            system = body["messages"][0]["content"]
            content = RELATIONS if "relationship" in system.lower().split("\n")[0] or "ENTITIES list" in system else ENTITIES
            payload = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                                  "choices": [{"index": 0, "finish_reason": "stop",
                                               "message": {"role": "assistant", "content": json.dumps(content)}}]}).encode()
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def server(monkeypatch):
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    Handler.script, Handler.seen = [], []
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("GROQ_BASE_URL", f"http://127.0.0.1:{httpd.server_port}")
    yield Handler
    httpd.shutdown()


def real_client(retries=2):
    return GroqClient("test-key", "test-model", timeout=5, max_retries=retries, sleep=lambda s: None)


def test_request_is_well_formed(server):
    assert real_client().complete_json("sys", "usr") == ENTITIES
    request = server.seen[0]
    assert request["path"].endswith("/chat/completions") and request["auth"] == "Bearer test-key"
    assert request["body"]["model"] == "test-model"
    assert request["body"]["response_format"] == {"type": "json_object"}
    assert [m["role"] for m in request["body"]["messages"]] == ["system", "user"]


def test_real_sdk_rate_limit_is_retried(server):
    server.script = [429, 200]
    assert real_client().complete_json("sys", "usr") == ENTITIES
    assert len(server.seen) == 2


def test_real_sdk_rate_limit_gives_up(server):
    server.script = [429, 429, 429]
    with pytest.raises(LLMRateLimitError):
        real_client(retries=2).complete_json("sys", "usr")
    assert len(server.seen) == 3


def test_real_sdk_auth_failure_is_fatal(server):
    server.script = [401]
    with pytest.raises(LLMAuthError):
        real_client().complete_json("sys", "usr")
    assert len(server.seen) == 1


def test_real_sdk_server_error_then_success(server):
    server.script = [500, 200]
    assert real_client().complete_json("sys", "usr") == ENTITIES


def test_full_service_run_through_the_real_sdk(server):
    settings = Settings(groq_api_key="test-key", groq_model="test-model", llm_max_retries=0)
    result = KnowledgeGraphService(settings, mode="llm").analyze([("a.txt", SAMPLE_TEXT.encode())])
    assert {e.name for e in result.entities} == {"Rahul Verma", "Orbit Analytics"}
    assert {(r.source_entity, r.relation_type, r.target_entity) for r in result.relationships} == {
        ("Rahul Verma", "WORKS_FOR", "Orbit Analytics")}
    assert all(e.method == "llm" for e in result.entities)
    assert result.kg.edge_count == 1
