"""API failure handling and JSON validation of the Groq wrapper (all mocked)."""
import groq
import httpx
import pytest

from config.settings import Settings
from llm.errors import (LLMAuthError, LLMConnectionError, LLMError, LLMRateLimitError,
                        LLMResponseError, LLMTimeoutError, LLMUnavailableError)
from llm.groq_client import GroqClient
from llm.json_utils import parse_json_object

REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
GOOD = '{"entities": []}'


def status_error(cls, code, message="boom", headers=None):
    return cls(message, response=httpx.Response(code, request=REQUEST, headers=headers or {}), body=None)


def make_client(fake_groq, replies, retries=2):
    fake = fake_groq(replies)
    sleeps = []
    client = GroqClient("key", "m", max_retries=retries, client=fake, sleep=sleeps.append)
    return client, fake, sleeps


# ------------------------------------------------------------------ JSON parsing
@pytest.mark.parametrize("text", [
    '{"a": 1}', '```json\n{"a": 1}\n```', 'Sure! Here you go:\n{"a": 1}\nHope that helps.', '  \n{"a": 1}  ',
])
def test_parse_json_object_accepts_common_shapes(text):
    assert parse_json_object(text) == {"a": 1}


@pytest.mark.parametrize("text", [None, "", "   ", "not json at all", "{broken: json}", "[1, 2, 3]", '"just a string"'])
def test_parse_json_object_rejects_bad_input(text):
    with pytest.raises(LLMResponseError):
        parse_json_object(text)


# ------------------------------------------------------------------- happy path
def test_success_returns_parsed_dict(fake_groq):
    client, fake, sleeps = make_client(fake_groq, ['```json\n{"entities": [1]}\n```'])
    assert client.complete_json("sys", "usr") == {"entities": [1]}
    assert len(fake.calls) == 1 and sleeps == []
    assert fake.calls[0]["messages"][0] == {"role": "system", "content": "sys"}
    assert fake.calls[0]["temperature"] == 0.0


def test_missing_api_key_is_reported_without_calling_the_network():
    with pytest.raises(LLMUnavailableError, match="GROQ_API_KEY"):
        GroqClient(None, "m")
    with pytest.raises(LLMUnavailableError):
        GroqClient.from_settings(Settings(groq_api_key=None))


# --------------------------------------------------------------------- rate limit
def test_rate_limit_is_retried_and_honours_retry_after(fake_groq):
    err = status_error(groq.RateLimitError, 429, headers={"retry-after": "3"})
    client, fake, sleeps = make_client(fake_groq, [err, GOOD])
    assert client.complete_json("s", "u") == {"entities": []}
    assert len(fake.calls) == 2 and sleeps == [3.0]


def test_rate_limit_exhausts_retries(fake_groq):
    client, fake, sleeps = make_client(fake_groq, [status_error(groq.RateLimitError, 429)], retries=2)
    with pytest.raises(LLMRateLimitError) as info:
        client.complete_json("s", "u")
    assert len(fake.calls) == 3 and len(sleeps) == 2 and not info.value.fatal


def test_backoff_is_capped(fake_groq):
    err = status_error(groq.RateLimitError, 429, headers={"retry-after": "9999"})
    client, _, sleeps = make_client(fake_groq, [err], retries=1)
    with pytest.raises(LLMRateLimitError):
        client.complete_json("s", "u")
    assert sleeps == [20.0]


# ---------------------------------------------------------- timeouts / connection
def test_timeout_then_success(fake_groq):
    client, fake, _ = make_client(fake_groq, [groq.APITimeoutError(request=REQUEST), GOOD])
    assert client.complete_json("s", "u") == {"entities": []} and len(fake.calls) == 2


def test_timeout_exhausted(fake_groq):
    client, _, _ = make_client(fake_groq, [groq.APITimeoutError(request=REQUEST)])
    with pytest.raises(LLMTimeoutError):
        client.complete_json("s", "u")


def test_connection_error(fake_groq):
    client, fake, _ = make_client(fake_groq, [groq.APIConnectionError(request=REQUEST)], retries=1)
    with pytest.raises(LLMConnectionError):
        client.complete_json("s", "u")
    assert len(fake.calls) == 2


def test_server_error_is_retried(fake_groq):
    client, fake, _ = make_client(fake_groq, [status_error(groq.InternalServerError, 503), GOOD])
    assert client.complete_json("s", "u") == {"entities": []} and len(fake.calls) == 2


# ---------------------------------------------------------------- auth and others
@pytest.mark.parametrize("cls,code", [(groq.AuthenticationError, 401), (groq.PermissionDeniedError, 403)])
def test_auth_errors_are_fatal_and_not_retried(fake_groq, cls, code):
    client, fake, sleeps = make_client(fake_groq, [status_error(cls, code)])
    with pytest.raises(LLMAuthError) as info:
        client.complete_json("s", "u")
    assert info.value.fatal and len(fake.calls) == 1 and sleeps == []
    assert "key" in str(info.value).lower()


def test_unknown_model_message_mentions_groq_model(fake_groq):
    client, _, _ = make_client(fake_groq, [status_error(groq.NotFoundError, 404, "model_not_found")], retries=0)
    with pytest.raises(LLMError, match="GROQ_MODEL"):
        client.complete_json("s", "u")


def test_unexpected_exception_is_wrapped(fake_groq):
    client, _, _ = make_client(fake_groq, [ValueError("weird")], retries=0)
    with pytest.raises(LLMError, match="ValueError"):
        client.complete_json("s", "u")


def test_error_messages_never_contain_the_api_key(fake_groq):
    client, _, _ = make_client(fake_groq, [status_error(groq.AuthenticationError, 401, "bad key key")], retries=0)
    with pytest.raises(LLMAuthError) as info:
        client.complete_json("s", "u")
    assert "key" in str(info.value) and "GROQ_API_KEY" in str(info.value)


# -------------------------------------------------------------------- invalid JSON
def test_invalid_json_is_retried_then_succeeds(fake_groq):
    client, fake, _ = make_client(fake_groq, ["this is not json", GOOD])
    assert client.complete_json("s", "u") == {"entities": []} and len(fake.calls) == 2


def test_invalid_json_every_time_raises(fake_groq):
    client, fake, _ = make_client(fake_groq, ["still not json"], retries=1)
    with pytest.raises(LLMResponseError):
        client.complete_json("s", "u")
    assert len(fake.calls) == 2


def test_empty_content_raises(fake_groq):
    client, _, _ = make_client(fake_groq, [None], retries=0)
    with pytest.raises(LLMResponseError, match="empty"):
        client.complete_json("s", "u")


def test_groq_json_validate_failed_maps_to_response_error(fake_groq):
    client, _, _ = make_client(fake_groq, [status_error(groq.BadRequestError, 400, "json_validate_failed")], retries=0)
    with pytest.raises(LLMResponseError):
        client.complete_json("s", "u")
