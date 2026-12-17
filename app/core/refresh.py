"""
Rafraîchir le corpus de la démo : Open Agenda → nettoyage → index FAISS (besoin B6).

Pourquoi (phase 4) : le corpus « à venir uniquement » périme chaque jour. En v1, la mise à jour
était manuelle (scripts 00 → 01 → 02). La démo publique la refait elle-même : au démarrage si
l'index n'existe pas encore, puis toutes les `REFRESH_INTERVAL_HOURS` heures dans un thread.

Le nouvel index est construit à côté de l'ancien, puis échangé d'un coup (une seule affectation
de `app.state.vectorstore`) : les questions en cours continuent sur l'ancien index, jamais sur
un index à moitié construit. En cas d'échec (Open Agenda indisponible…), l'ancien index reste.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import pandas as pd
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from app.data.fetch import fetch_events, save_events
from app.data.preprocessing import HISTORY_DAYS, preprocess
from app.vectorstore.build import build_index, chunk_documents, save_index, to_documents

logger = logging.getLogger(__name__)

REGION = "Grand Est"


def fetch_upcoming_events(region: str = REGION) -> pd.DataFrame:
    """Événements Open Agenda de la région dont la dernière date n'est pas passée."""
    min_last_date = (datetime.now(timezone.utc) - timedelta(days=HISTORY_DAYS)).date().isoformat()
    return fetch_events(region, min_last_date=min_last_date)


def rebuild_corpus(
    raw_path: Path,
    interim_path: Path,
    index_path: Path,
    embeddings: Embeddings,
    fetch: Callable[[], pd.DataFrame] = fetch_upcoming_events,
) -> tuple[VectorStore, int]:
    """Chaîne complète : récupération, nettoyage, index (sauvegardé sur disque).
    Retourne le nouvel index et le nombre d'événements retenus."""
    save_events(fetch(), raw_path)
    df = preprocess(raw_path, interim_path)
    vectorstore = build_index(chunk_documents(to_documents(df)), embeddings)
    save_index(vectorstore, index_path)
    return vectorstore, len(df)


def refresh_state(state, fetch: Callable[[], pd.DataFrame] = fetch_upcoming_events) -> bool:
    """Reconstruire le corpus et remplacer l'index servi par l'API. False en cas d'échec
    (l'index précédent reste alors en service)."""
    try:
        vectorstore, n_events = rebuild_corpus(
            state.raw_path, state.interim_path, state.index_path, state.embeddings, fetch=fetch
        )
    except Exception:
        logger.exception("Rafraîchissement du corpus impossible : l'index précédent est conservé.")
        return False
    state.vectorstore = vectorstore
    state.corpus_refreshed_at = datetime.now(timezone.utc)
    logger.info("Corpus rafraîchi : %d événements.", n_events)
    return True


def start_periodic_refresh(
    state, interval_hours: float, refresh: Callable[[object], bool] | None = None
) -> threading.Event:
    """Lancer le rafraîchissement périodique dans un thread démon. Retourne l'événement
    qui l'arrête (posé à l'arrêt de l'application). `refresh` : reconstruction locale par défaut
    (API) ; la démo Streamlit passe le téléchargement de l'index publié (app/core/demo_index.py)."""
    stop = threading.Event()
    refresh = refresh or refresh_state

    def loop() -> None:
        while not stop.wait(interval_hours * 3600):
            refresh(state)

    threading.Thread(target=loop, name="corpus-refresh", daemon=True).start()
    return stop
