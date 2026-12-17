"""Démo Streamlit (phase 4) : page complète exécutée par AppTest, sans réseau.

Open Agenda, le modèle d'embedding et Mistral sont remplacés par des doublures ; le reste
(construction du corpus, chaîne RAG, limites d'usage, rendu) est le vrai code."""

import tempfile
from pathlib import Path

import pytest
import streamlit as st
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from streamlit.testing.v1 import AppTest

import app.core.demo_index as demo_index
import app.core.refresh as refresh
import app.rag.chain as chain
import app.vectorstore.build as build
from app.core.demo_index import build_published_index
from tests.test_demo import _raw_events

SCRIPT = str(Path(__file__).resolve().parent.parent / "demo" / "streamlit_app.py")


@pytest.fixture
def demo(monkeypatch, tmp_path, fake_embeddings):
    # Index « publié » dans un dossier local, servi à la place de la release GitHub (D21).
    release = tmp_path / "release"
    build_published_index(release, fake_embeddings, fetch=_raw_events)
    monkeypatch.setattr(
        demo_index, "http_get", lambda url: (release / url.rsplit("/", 1)[1]).read_bytes()
    )
    # Repli (release inaccessible) : construction sur place, sans réseau.
    original_refresh = refresh.refresh_state
    monkeypatch.setattr(
        refresh, "refresh_state", lambda state: original_refresh(state, fetch=_raw_events)
    )
    monkeypatch.setattr(build, "get_embeddings", lambda: fake_embeddings)
    monkeypatch.setattr(
        chain, "get_llm", lambda: FakeListChatModel(responses=["**Lecture de contes** samedi."])
    )
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("REFRESH_INTERVAL_HOURS", "0")
    monkeypatch.setenv("DEMO_MAX_PER_IP_PER_HOUR", "1")
    st.cache_resource.clear()
    page = AppTest.from_file(SCRIPT, default_timeout=60)
    yield page
    st.cache_resource.clear()


def test_page_shows_ai_notice_licence_and_refresh_date(demo):
    demo.run()
    assert not demo.exception
    assert "intelligence artificielle" in demo.info[0].value
    footer = " ".join(c.value for c in demo.caption)
    assert "Licence Ouverte" in footer and "dernière mise à jour" in footer
    # Index téléchargé depuis la release, pas reconstruit sur place.
    assert list((Path(tempfile.gettempdir()) / "puls-events-demo" / "index").glob("*/index.faiss"))
    assert not (Path(tempfile.gettempdir()) / "puls-events-demo" / "raw.parquet").exists()


def test_page_builds_the_corpus_when_the_release_is_unreachable(demo, monkeypatch):
    def offline(url):
        raise ConnectionError("GitHub indisponible")

    monkeypatch.setattr(demo_index, "http_get", offline)
    demo.run()
    assert not demo.exception
    assert (Path(tempfile.gettempdir()) / "puls-events-demo" / "index" / "index.faiss").exists()


def test_question_gets_answer_with_sources_then_hits_the_limit(demo):
    demo.run()
    demo.text_area(key="question").set_value("Des contes à Nancy ?")
    demo.button[3].click().run()  # 3 boutons d'exemple, puis « Demander »
    assert not demo.exception
    texts = " ".join(m.value for m in demo.markdown)
    assert "Lecture de contes" in texts and "https://openagenda.com/e/42" in texts

    demo.button[3].click().run()
    assert "Trop de questions" in demo.warning[0].value


def test_example_button_fills_the_question(demo):
    demo.run()
    demo.button[0].click().run()
    assert demo.text_area(key="question").value == "Que faire à Nancy ce week-end ?"
