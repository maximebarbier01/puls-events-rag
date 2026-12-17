"""Index préconstruit de la démo (D21) : construction, publication simulée, téléchargement."""

import json
from types import SimpleNamespace

import pytest

from app.core.demo_index import (
    MANIFEST_NAME,
    build_published_index,
    download_index,
    refresh_from_release,
)
from tests.test_demo import _raw_events

BASE_URL = "https://exemple.test/demo-index"


@pytest.fixture
def published(tmp_path, fake_embeddings):
    """Un index « publié » dans un dossier, servi par un faux téléchargement."""
    folder = tmp_path / "release"
    manifest = build_published_index(folder, fake_embeddings, fetch=_raw_events)

    def get(url: str) -> bytes:
        assert url.startswith(BASE_URL + "/")
        return (folder / url.rsplit("/", 1)[1]).read_bytes()

    return SimpleNamespace(folder=folder, manifest=manifest, get=get)


def test_build_writes_index_and_manifest(published):
    manifest = json.loads((published.folder / MANIFEST_NAME).read_text())
    assert manifest["n_events"] == 1
    assert manifest["region"] == "Grand Est"
    assert set(manifest["sha256"]) == {"index.faiss", "index.pkl"}


def test_download_checks_and_loads_the_index(tmp_path, published, fake_embeddings):
    vectorstore, manifest = download_index(
        BASE_URL, tmp_path / "dl", fake_embeddings, get=published.get
    )
    assert vectorstore.index.ntotal >= 1
    assert manifest["built_at"] == published.manifest["built_at"]


def test_download_rejects_a_file_that_does_not_match_the_manifest(
    tmp_path, published, fake_embeddings
):
    (published.folder / "index.pkl").write_bytes(b"publication en cours")
    with pytest.raises(ValueError, match="Empreinte"):
        download_index(BASE_URL, tmp_path / "dl", fake_embeddings, get=published.get)


def test_download_rejects_another_embedding_model(tmp_path, published, fake_embeddings):
    manifest = dict(published.manifest, embedding_model="autre-modele")
    with pytest.raises(ValueError, match="autre-modele"):
        download_index(
            BASE_URL, tmp_path / "dl", fake_embeddings, manifest=manifest, get=published.get
        )


def _state(tmp_path, fake_embeddings):
    return SimpleNamespace(
        index_path=tmp_path / "demo",
        embeddings=fake_embeddings,
        vectorstore="ancien index",
        corpus_refreshed_at=None,
        manifest=None,
    )


def test_refresh_swaps_once_then_waits_for_a_newer_index(tmp_path, published, fake_embeddings):
    state = _state(tmp_path, fake_embeddings)
    assert refresh_from_release(state, BASE_URL, get=published.get) is True
    assert state.vectorstore.index.ntotal >= 1
    assert state.corpus_refreshed_at.isoformat() == published.manifest["built_at"]
    # Même manifeste : rien à télécharger.
    loaded = state.vectorstore
    assert refresh_from_release(state, BASE_URL, get=published.get) is False
    assert state.vectorstore is loaded


def test_failed_refresh_keeps_the_current_index(tmp_path, fake_embeddings):
    def offline(url: str) -> bytes:
        raise ConnectionError("GitHub indisponible")

    state = _state(tmp_path, fake_embeddings)
    assert refresh_from_release(state, BASE_URL, get=offline) is False
    assert state.vectorstore == "ancien index"
    assert state.corpus_refreshed_at is None
