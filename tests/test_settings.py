from config.settings import DEFAULT_GROQ_MODEL, Settings


def clear(monkeypatch):
    for name in ["GROQ_API_KEY", "GROQ_MODEL", "MAX_FILE_SIZE_MB", "CHUNK_SIZE", "LLM_TIMEOUT_SECONDS",
                 "LLM_MAX_RETRIES", "LLM_TEMPERATURE"]:
        monkeypatch.delenv(name, raising=False)


def test_defaults_without_environment(monkeypatch):
    clear(monkeypatch)
    s = Settings.from_env(load_env_file=False)
    assert not s.has_api_key and s.api_key_status == "not set"
    assert s.groq_model == DEFAULT_GROQ_MODEL and s.max_file_size_mb == 10 and s.chunk_size == 3000


def test_values_are_read_from_environment(monkeypatch):
    clear(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "  secret-123  ")
    monkeypatch.setenv("GROQ_MODEL", "my/model")
    monkeypatch.setenv("CHUNK_SIZE", "1500")
    s = Settings.from_env(load_env_file=False)
    assert s.groq_api_key == "secret-123" and s.groq_model == "my/model" and s.chunk_size == 1500
    assert s.api_key_status == "configured"


def test_invalid_numbers_fall_back_to_defaults(monkeypatch):
    clear(monkeypatch)
    monkeypatch.setenv("CHUNK_SIZE", "abc")
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "-5")
    monkeypatch.setenv("GROQ_API_KEY", "   ")
    s = Settings.from_env(load_env_file=False)
    assert s.chunk_size == 3000 and s.max_file_size_mb == 10 and not s.has_api_key


def test_api_key_never_appears_in_repr_or_str():
    s = Settings(groq_api_key="super-secret-value")
    assert "super-secret-value" not in repr(s) and "super-secret-value" not in str(s)


def test_env_example_and_gitignore_protect_the_key():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    assert "GROQ_API_KEY=" in (root / ".env.example").read_text()
    assert ".env" in (root / ".gitignore").read_text().splitlines()
    for path in root.rglob("*.py"):
        if "tests" not in path.parts:
            assert "gsk_" not in path.read_text(encoding="utf-8"), f"possible hard-coded key in {path}"
