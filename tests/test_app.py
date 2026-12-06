"""Headless UI test: drives the real Streamlit app (no browser, no API key)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["Home Dashboard", "Document Upload", "Extracted Text", "Entity Extraction", "Relationship Extraction",
         "Knowledge Graph", "Graph Explorer", "Search and Query", "Export and Reports", "Settings"]


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")          # an empty value also stops .env from being used
    return AppTest.from_file(APP, default_timeout=120).run()


def click(at, label):
    next(b for b in at.button if b.label == label).click()
    return at.run()


def metrics(at):
    return {m.label: m.value for m in at.metric}


def test_app_launches_without_api_key(app):
    assert not app.exception
    assert metrics(app)["Documents"] == "0"
    assert any("GROQ_API_KEY" in w.value for w in app.warning)


def test_full_workflow_and_every_page_renders(app):
    click(app, "Load sample documents")
    assert metrics(app)["Documents"] == "3"
    click(app, "Run full pipeline")
    m = metrics(app)
    assert int(m["Entities"]) > 20 and int(m["Relationships"]) > 10
    assert int(m["Graph nodes"]) > 10 and int(m["Graph edges"]) > 10
    for page in PAGES:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, f"{page}: {[e.value for e in app.exception]}"


def test_search_page_finds_entity(app):
    click(app, "Load sample documents")
    click(app, "Run full pipeline")
    app.sidebar.radio[0].set_value("Search and Query").run()
    app.text_input[0].set_value("orbit").run()
    assert not app.exception
    assert any("Orbit Analytics" in str(df.value.to_dict()) for df in app.dataframe)


def test_empty_state_pages_guide_the_user(app):
    for page in PAGES[2:9]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception and app.info, page
