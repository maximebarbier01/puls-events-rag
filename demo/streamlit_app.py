"""
Démo publique Puls-Events (v2, phase 4) sur Streamlit Community Cloud.

Même système que celui mesuré par l'évaluation : `answer_question()` (app/rag/chain.py), avec la
consigne, le modèle et la recherche par défaut. Seule l'interface change par rapport à l'API.

Réutilise :
- app/core/demo_index.py : index préconstruit chaque jour par GitHub Actions et publié dans la
  release `demo-index` (D21) ; téléchargé au démarrage, puis toutes les `REFRESH_INTERVAL_HOURS`
  heures (6 par défaut ici) on regarde si un index plus récent est publié. Si la release est
  inaccessible au démarrage, le corpus est construit sur place (app/core/refresh.py, plus lent) ;
- app/core/limits.py : limites d'usage par visiteur et par jour (coût maîtrisé).

Lancement local :
    poetry install --with demo
    poetry run streamlit run demo/streamlit_app.py

Configuration (secrets Streamlit, ou variables d'environnement / .env en local) :
MISTRAL_API_KEY (obligatoire), REFRESH_INTERVAL_HOURS, DEMO_MAX_PER_IP_PER_HOUR, DEMO_MAX_PER_DAY,
DEMO_INDEX_URL (adresse de la release, rarement utile).
Les clés de premier niveau des secrets Streamlit sont aussi exposées en variables d'environnement.
"""

from __future__ import annotations

import logging
import sys
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import streamlit as st

# Streamlit place le dossier du script (demo/) dans sys.path, pas la racine du dépôt.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import (  # noqa: E402
    QUESTION_MAX_LENGTH,
    get_demo_index_url,
    get_refresh_interval_hours,
    load_env,
)
from app.core.demo_index import refresh_from_release  # noqa: E402
from app.core.limits import UsageLimitExceeded, build_limiter  # noqa: E402
from app.core.refresh import refresh_state, start_periodic_refresh  # noqa: E402
from app.rag.chain import answer_question, get_llm  # noqa: E402
from app.vectorstore.build import get_embeddings  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_REFRESH_HOURS = 6
EXAMPLES = [
    "Que faire à Nancy ce week-end ?",
    "Quelles expositions à Metz la semaine prochaine ?",
    "Des spectacles pour enfants à Reims demain ?",
]
DATA_URL = "https://public.opendatasoft.com/explore/dataset/evenements-publics-openagenda/"
LICENCE_URL = "https://www.etalab.gouv.fr/wp-content/uploads/2014/05/Licence_Ouverte.pdf"


@st.cache_resource(show_spinner="Préparation de l'assistant : chargement des événements…")
def load_demo_state() -> SimpleNamespace:
    """Charger une seule fois par processus (partagé entre tous les visiteurs) : modèle
    d'embedding, client Mistral, limites d'usage et index publié (D21).

    Les fichiers vont dans un dossier temporaire : le disque de l'hébergeur est éphémère, et en
    local on ne touche pas à l'index de travail (index/events_faiss)."""
    load_env()
    workdir = Path(tempfile.gettempdir()) / "puls-events-demo"
    state = SimpleNamespace(
        raw_path=workdir / "raw.parquet",
        interim_path=workdir / "events_clean.parquet",
        index_path=workdir / "index",
        embeddings=get_embeddings(),
        llm=get_llm(),
        limiter=build_limiter(),
        vectorstore=None,
        corpus_refreshed_at=None,
        manifest=None,
    )
    index_url = get_demo_index_url()

    def refresh(current) -> bool:
        return refresh_from_release(current, index_url)

    if not refresh(state):
        logger.warning("Index publié indisponible : construction du corpus sur place.")
        if not refresh_state(state):
            raise RuntimeError("Aucun index disponible (release et Open Agenda inaccessibles).")
    interval = get_refresh_interval_hours(default=DEFAULT_REFRESH_HOURS)
    if interval > 0:
        start_periodic_refresh(state, interval, refresh=refresh)
    return state


def visitor_key() -> str:
    """Identifiant du visiteur pour la limite horaire : première adresse de X-Forwarded-For
    derrière le proxy de l'hébergeur, sinon l'adresse de connexion, sinon la session."""
    forwarded = st.context.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    ip = st.context.ip_address
    if isinstance(ip, str) and ip:
        return ip
    return st.session_state.setdefault("session_key", f"session-{uuid.uuid4()}")


def unique_sources(documents) -> list[dict]:
    """Un événement découpé en plusieurs extraits n'apparaît qu'une fois."""
    sources, seen = [], set()
    for doc in documents:
        key = doc.metadata.get("uid") or doc.metadata.get("title_fr")
        if key in seen:
            continue
        seen.add(key)
        sources.append(doc.metadata)
    return sources


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    st.markdown("**Événements consultés pour répondre**")
    lines = []
    for meta in sources:
        title = meta.get("title_fr") or "Événement"
        url = meta.get("canonicalurl")
        label = f"[{title}]({url})" if url else title
        details = " · ".join(v for v in (meta.get("daterange_fr"), meta.get("location_city")) if v)
        lines.append(f"- {label}" + (f" — {details}" if details else ""))
    st.markdown("\n".join(lines))


def main() -> None:
    st.set_page_config(page_title="Puls-Events", page_icon="🎭", layout="centered")
    st.title("🎭 Puls-Events")
    st.caption("Assistant d'événements culturels à venir dans le Grand Est")

    # AI Act, article 50 : informer clairement que l'on échange avec une IA.
    st.info(
        "**Vous échangez avec une intelligence artificielle.** Les réponses sont générées "
        "automatiquement à partir des événements publiés sur Open Agenda. Elles peuvent contenir "
        "des erreurs : vérifiez les détails sur la page de l'événement avant de vous déplacer."
    )

    state = load_demo_state()

    st.write("Exemples :")
    columns = st.columns(len(EXAMPLES))
    for column, example in zip(columns, EXAMPLES):
        if column.button(example, use_container_width=True):
            st.session_state["question"] = example

    with st.form("ask"):
        question = st.text_area(
            "Votre question",
            key="question",
            max_chars=QUESTION_MAX_LENGTH,
            placeholder="Ex. : Quels concerts à Strasbourg ce week-end ?",
        )
        submitted = st.form_submit_button("Demander", type="primary")

    if submitted:
        question = question.strip()
        if not question:
            st.warning("Écrivez une question.")
        else:
            try:
                state.limiter.check(visitor_key())
            except UsageLimitExceeded as error:
                st.warning(str(error))
            else:
                with st.spinner("Recherche des événements et rédaction de la réponse…"):
                    try:
                        result = answer_question(state.vectorstore, state.llm, question)
                    except Exception:
                        # La question n'est jamais journalisée (RGPD).
                        logger.exception("Échec de la génération d'une réponse.")
                        result = None
                if result is None:
                    st.error("Le système n'a pas pu générer de réponse pour le moment.")
                else:
                    st.markdown(result.answer)
                    render_sources(unique_sources(result.sources))

    st.divider()
    refreshed = ""
    if state.corpus_refreshed_at is not None:
        local = state.corpus_refreshed_at.astimezone(ZoneInfo("Europe/Paris"))
        refreshed = f" (dernière mise à jour : {local:%d/%m/%Y à %H:%M})"
    st.caption(
        f"Données : [événements publics OpenAgenda]({DATA_URL}) (éditeur : OpenAgenda, "
        f"diffusion OpenDataSoft), sous [Licence Ouverte v1.0]({LICENCE_URL}). "
        f"Corpus mis à jour automatiquement{refreshed}."
    )
    st.caption(
        "Vie privée : vos questions ne sont pas conservées. Elles sont transmises à l'API Mistral "
        "pour générer la réponse. L'adresse IP n'est gardée qu'en mémoire, une heure au plus, "
        "pour limiter le nombre de questions."
    )
    st.caption(
        "Projet personnel de démonstration (portfolio data science) · "
        "[code source](https://github.com/maximebarbier01/puls-events-rag)"
    )


if __name__ == "__main__":
    main()
