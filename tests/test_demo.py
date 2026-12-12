"""Tests de la démo publique (v2, phase 4) : limites d'usage, rafraîchissement du corpus,
page web, longueur des questions, sources dédoublonnées, questions non journalisées.
Aucun appel réseau : Open Agenda et Mistral sont remplacés par des faux."""

import logging
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.api.limits import UsageLimiter, client_ip
from app.core.refresh import refresh_state
from app.main import app
from app.vectorstore.build import build_index

# --- Limites d'usage


class Clock:
    def __init__(self, now: float = 1_796_400_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_limit_per_ip_over_a_sliding_hour():
    clock = Clock()
    limiter = UsageLimiter(per_ip_per_hour=2, per_day=0, clock=clock)
    limiter.check("1.1.1.1")
    limiter.check("1.1.1.1")
    with pytest.raises(HTTPException) as error:
        limiter.check("1.1.1.1")
    assert error.value.status_code == 429
    limiter.check("2.2.2.2")  # une autre adresse n'est pas bloquée
    clock.now += 3601
    limiter.check("1.1.1.1")  # une heure plus tard, de nouveau autorisée


def test_daily_cap_for_all_visitors_resets_the_next_day():
    clock = Clock()
    limiter = UsageLimiter(per_ip_per_hour=0, per_day=2, clock=clock)
    limiter.check("1.1.1.1")
    limiter.check("2.2.2.2")
    with pytest.raises(HTTPException):
        limiter.check("3.3.3.3")
    clock.now += 24 * 3600
    limiter.check("3.3.3.3")


def test_ips_are_forgotten_after_an_hour():
    clock = Clock()
    limiter = UsageLimiter(per_ip_per_hour=5, per_day=0, clock=clock)
    limiter.check("1.1.1.1")
    clock.now += 3601
    limiter.check("2.2.2.2")
    assert list(limiter._by_ip) == ["2.2.2.2"]


def test_client_ip_uses_the_first_forwarded_address():
    request = SimpleNamespace(
        headers={"x-forwarded-for": "203.0.113.5, 10.0.0.1"},
        client=SimpleNamespace(host="10.0.0.2"),
    )
    assert client_ip(request) == "203.0.113.5"
    request = SimpleNamespace(headers={}, client=SimpleNamespace(host="127.0.0.1"))
    assert client_ip(request) == "127.0.0.1"


# --- Rafraîchissement du corpus


def _raw_events() -> pd.DataFrame:
    now = pd.Timestamp.now(tz="UTC")
    return pd.DataFrame(
        [
            {
                "uid": "42",
                "title_fr": "Lecture de contes",
                "description_fr": "Pour les enfants.",
                "longdescription_fr": "<p>Des histoires.</p>",
                "conditions_fr": None,
                "keywords_fr": ["conte"],
                "accessibility_label_fr": None,
                "daterange_fr": "Samedi",
                "firstdate_begin": now,
                "lastdate_end": now + pd.Timedelta(days=3),
                "location_name": "Médiathèque",
                "location_city": "Nancy",
                "location_lat": 48.69,
                "location_lon": 6.18,
                "canonicalurl": "https://openagenda.com/e/42",
                "originagenda_title": "Médiathèque",
                "status": '{"id": 1, "label": {"fr": "Programmé"}}',
            }
        ]
    )


def _state(tmp_path, fake_embeddings):
    return SimpleNamespace(
        raw_path=tmp_path / "raw.parquet",
        interim_path=tmp_path / "interim.parquet",
        index_path=tmp_path / "index",
        embeddings=fake_embeddings,
        vectorstore="ancien index",
        corpus_refreshed_at=None,
    )


def test_refresh_replaces_the_index_and_saves_it(tmp_path, fake_embeddings):
    state = _state(tmp_path, fake_embeddings)
    assert refresh_state(state, fetch=_raw_events) is True
    assert state.vectorstore.index.ntotal >= 1
    assert state.corpus_refreshed_at is not None
    assert (tmp_path / "index" / "index.faiss").exists()


def test_failed_refresh_keeps_the_previous_index(tmp_path, fake_embeddings):
    def broken_fetch():
        raise ConnectionError("Open Agenda indisponible")

    state = _state(tmp_path, fake_embeddings)
    assert refresh_state(state, fetch=broken_fetch) is False
    assert state.vectorstore == "ancien index"
    assert state.corpus_refreshed_at is None


# --- API de la démo


@pytest.fixture
def demo_client(fake_embeddings):
    docs = [
        Document(
            page_content="Concert A, premier extrait",
            metadata={"uid": "1", "title_fr": "Concert A", "location_city": "Metz"},
        ),
        Document(
            page_content="Concert A, second extrait",
            metadata={"uid": "1", "title_fr": "Concert A", "location_city": "Metz"},
        ),
        Document(
            page_content="Expo B",
            metadata={"uid": "2", "title_fr": "Expo B", "location_city": "Metz"},
        ),
    ]
    app.state.embeddings = fake_embeddings
    app.state.vectorstore = build_index(docs, fake_embeddings)
    app.state.llm = FakeListChatModel(responses=["Voici le concert A."] * 10)
    app.state.limiter = UsageLimiter(per_ip_per_hour=2, per_day=0)
    app.state.corpus_refreshed_at = None
    yield TestClient(app)
    app.state.limiter = None


def test_demo_page_is_served_with_the_ai_notice(demo_client):
    response = demo_client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Vous échangez avec une intelligence artificielle" in response.text
    assert "Licence Ouverte" in response.text


def test_question_length_is_bounded(demo_client):
    assert demo_client.post("/ask", json={"question": "x" * 301}).status_code == 422


def test_sources_are_deduplicated_by_event(demo_client):
    response = demo_client.post("/ask", json={"question": "Quels concerts ?"})
    titles = [s["title"] for s in response.json()["sources"]]
    assert len(titles) == len(set(titles))


def test_ask_is_rate_limited(demo_client):
    for _ in range(2):
        assert demo_client.post("/ask", json={"question": "Quels concerts ?"}).status_code == 200
    response = demo_client.post("/ask", json={"question": "Quels concerts ?"})
    assert response.status_code == 429


def test_question_is_not_logged_on_error(demo_client, caplog):
    class BrokenLLM:
        def invoke(self, messages):
            raise RuntimeError("panne")

    app.state.llm = BrokenLLM()
    with caplog.at_level(logging.ERROR):
        response = demo_client.post("/ask", json={"question": "Ma question très personnelle"})
    assert response.status_code == 500
    assert "Ma question très personnelle" not in caplog.text
