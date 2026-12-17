"""
Point d'entrée de l'API FastAPI (référencé dans pyproject.toml : app.main:app).

Lancement local :
    poetry run uvicorn app.main:app --reload
Documentation Swagger générée automatiquement : http://localhost:8000/docs
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI


from app.api.limits import build_limiter
from app.api.routes import router
from app.core.config import (
    INDEX_PATH,
    INTERIM_DATA_PATH,
    RAW_DATA_PATH,
    get_refresh_interval_hours,
    load_env,
)
from app.core.refresh import refresh_state, start_periodic_refresh
from app.rag.chain import get_llm
from app.vectorstore.build import get_embeddings, load_index


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charger le modèle d'embedding, l'index FAISS et le client Mistral une seule
    fois au démarrage du serveur, et les garder en mémoire (app.state) pendant toute
    la durée de vie du processus.

    C'est ce qui répond au point de vigilance du sujet : "évitez de relancer toute
    la chaîne à chaque appel" — sans ça, chaque question rechargerait le modèle
    d'embedding et l'index à chaque requête, ce qui serait beaucoup trop lent.
    """
    load_env()

    # Chemins réutilisés par la route /rebuild (app/api/routes.py) : posés ici plutôt
    # qu'importés en dur dans les routes, pour rester redirigeables dans les tests.
    app.state.raw_path = RAW_DATA_PATH
    app.state.interim_path = INTERIM_DATA_PATH
    app.state.index_path = INDEX_PATH

    app.state.embeddings = get_embeddings()
    app.state.llm = get_llm()
    app.state.limiter = build_limiter()
    app.state.corpus_refreshed_at = None

    # Démo publique (phase 4) : sans index sur disque (premier démarrage sur l'hébergeur), on
    # construit le corpus avant de servir ; ensuite, rafraîchissement périodique si configuré.
    if (INDEX_PATH / "index.faiss").exists():
        app.state.vectorstore = load_index(INDEX_PATH, app.state.embeddings)
    elif not refresh_state(app.state):
        raise RuntimeError("Aucun index sur disque et construction du corpus impossible.")
    interval = get_refresh_interval_hours()
    stop_refresh = start_periodic_refresh(app.state, interval) if interval > 0 else None

    yield

    if stop_refresh is not None:
        stop_refresh.set()

    # Rien à nettoyer explicitement à l'arrêt (pas de connexion réseau/DB à fermer).


app = FastAPI(
    title="Puls-Events RAG API",
    description=(
        "API exposant le système RAG (LangChain + FAISS + Mistral) "
        "de recommandation d'événements culturels à venir dans le Grand Est."
    ),
    version="2.0.1",
    lifespan=lifespan,
)

logging.basicConfig(level=logging.INFO)

app.include_router(router)
