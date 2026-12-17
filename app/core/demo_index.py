"""
Index préconstruit de la démo publique (v2, phase 4, D21).

Pourquoi : construire l'index au démarrage de la démo (D19, D20) ne tient plus depuis que le
corpus « à venir » du Grand Est est passé de 699 à 3 851 événements (6 581 extraits, 17/12/2026) :
sur l'hébergeur gratuit (2 processeurs virtuels), le calcul des embeddings fait brider le
processeur et la page reste plusieurs minutes sur « Préparation de l'assistant ».

Désormais :
- une tâche GitHub Actions quotidienne (.github/workflows/demo_index.yml) construit l'index avec
  exactement la même chaîne (Open Agenda → nettoyage → découpage → MiniLM → FAISS) et le publie
  comme fichiers d'une release GitHub (`demo-index`) : `index.faiss`, `index.pkl`, `manifest.json` ;
- la démo télécharge ces fichiers au démarrage (quelques secondes), vérifie leur empreinte
  sha256, puis regarde périodiquement si un index plus récent a été publié.

Le système mesuré ne change pas : même index, même modèle d'embedding, même chaîne RAG.

Sécurité : `index.pkl` est un pickle (docstore LangChain), chargé avec
`allow_dangerous_deserialization`. Il ne provient que de la release de ce dépôt, construite par
notre propre workflow ; l'URL est fixée dans le code (ou par une variable d'environnement de
l'hébergeur), jamais par un visiteur.
"""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd
import requests
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from app.core.refresh import REGION, fetch_upcoming_events, rebuild_corpus
from app.vectorstore.build import EMBEDDING_MODEL_NAME, load_index

logger = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"
INDEX_FILES = ("index.faiss", "index.pkl")
DOWNLOAD_TIMEOUT_SECONDS = 60

Getter = Callable[[str], bytes]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_published_index(
    out_dir: Path,
    embeddings: Embeddings,
    fetch: Callable[[], pd.DataFrame] = fetch_upcoming_events,
) -> dict:
    """Construire l'index dans `out_dir` et y écrire le manifeste (date, taille, empreintes).
    Retourne le manifeste."""
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        _, n_events = rebuild_corpus(
            work / "raw.parquet", work / "clean.parquet", out_dir, embeddings, fetch=fetch
        )
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "region": REGION,
        "n_events": n_events,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "sha256": {name: _sha256(out_dir / name) for name in INDEX_FILES},
    }
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


def http_get(url: str) -> bytes:
    response = requests.get(url, timeout=DOWNLOAD_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.content


def fetch_manifest(base_url: str, get: Getter | None = None) -> dict:
    get = get or http_get  # résolu à l'appel : remplaçable dans les tests
    return json.loads(get(f"{base_url}/{MANIFEST_NAME}"))


def download_index(
    base_url: str,
    dest: Path,
    embeddings: Embeddings,
    manifest: dict | None = None,
    get: Getter | None = None,
) -> tuple[VectorStore, dict]:
    """Télécharger l'index publié dans `dest`, vérifier les empreintes, le charger."""
    get = get or http_get
    manifest = manifest or fetch_manifest(base_url, get)
    if manifest.get("embedding_model") != EMBEDDING_MODEL_NAME:
        raise ValueError(
            f"Index construit avec {manifest.get('embedding_model')}, "
            f"la démo utilise {EMBEDDING_MODEL_NAME}."
        )
    dest.mkdir(parents=True, exist_ok=True)
    for name in INDEX_FILES:
        path = dest / name
        path.write_bytes(get(f"{base_url}/{name}"))
        if _sha256(path) != manifest["sha256"][name]:
            # Cas typique : publication en cours (fichiers déjà remplacés, manifeste pas encore).
            raise ValueError(f"Empreinte inattendue pour {name} : index ignoré.")
    return load_index(dest, embeddings), manifest


def refresh_from_release(state, base_url: str, get: Getter | None = None) -> bool:
    """Remplacer l'index servi par l'index publié s'il est plus récent. True si l'index a été
    remplacé ; False s'il n'y a rien de nouveau ou en cas d'échec (l'index actuel reste)."""
    try:
        manifest = fetch_manifest(base_url, get)
        current = getattr(state, "manifest", None) or {}
        if manifest.get("built_at") == current.get("built_at"):
            return False
        dest = Path(state.index_path) / manifest["built_at"].replace(":", "-")
        vectorstore, manifest = download_index(
            base_url, dest, state.embeddings, manifest=manifest, get=get
        )
    except Exception:
        logger.exception("Index publié indisponible : l'index actuel est conservé.")
        return False
    state.vectorstore = vectorstore
    state.manifest = manifest
    state.corpus_refreshed_at = datetime.fromisoformat(manifest["built_at"])
    logger.info("Index publié chargé : %d événements.", manifest["n_events"])
    return True
