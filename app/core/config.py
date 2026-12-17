"""
Configuration centralisée de l'application : chemins du projet et variables
d'environnement. On évite volontairement d'ajouter la dépendance pydantic-settings
pour un simple besoin de config sur un POC — os.environ + python-dotenv suffisent,
comme dans les scripts CLI (scripts/03-ask.py).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Racine du projet, calculée depuis ce fichier (app/core/config.py -> app/core -> app -> racine)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Emplacements des données et de l'index, réutilisés par les scripts et l'API
RAW_DATA_PATH = PROJECT_ROOT / "data/raw/evenements-publics-openagenda.parquet"
INTERIM_DATA_PATH = PROJECT_ROOT / "data/interim/events_clean.parquet"
INDEX_PATH = PROJECT_ROOT / "index/events_faiss"


def load_env() -> None:
    """Charger les variables du fichier .env à la racine du projet.

    Appelé explicitement au démarrage de l'API (pas au moment de l'import de ce
    module), pour que le comportement reste prévisible et facile à tester.
    """
    load_dotenv(PROJECT_ROOT / ".env")


def get_rebuild_token() -> str | None:
    """Lire le jeton attendu pour protéger l'endpoint /rebuild.

    Retourne None si la variable n'est pas configurée : dans ce cas, l'endpoint doit
    refuser toute requête (fail-closed) plutôt que d'être ouvert par défaut.
    """
    return os.environ.get("REBUILD_TOKEN")


# --- Démo publique (v2, phase 4) : limites d'usage et rafraîchissement du corpus.
# Valeurs par défaut prudentes ; ajustables par variables d'environnement (secrets du Space).
QUESTION_MAX_LENGTH = 300


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def get_max_questions_per_ip_per_hour() -> int:
    """Questions autorisées par adresse IP et par heure glissante (0 = pas de limite)."""
    return _int_env("DEMO_MAX_PER_IP_PER_HOUR", 20)


def get_max_questions_per_day() -> int:
    """Questions autorisées par jour, tous visiteurs confondus (0 = pas de limite).
    Garde-fou de coût : chaque question est un appel payant à l'API Mistral."""
    return _int_env("DEMO_MAX_PER_DAY", 300)


def get_refresh_interval_hours(default: int = 0) -> int:
    """Intervalle de rafraîchissement automatique du corpus (0 = désactivé). Défaut 0 pour l'API
    en local, 24 pour la démo Streamlit."""
    return _int_env("REFRESH_INTERVAL_HOURS", default)


# Index préconstruit de la démo (D21) : publié chaque jour par .github/workflows/demo_index.yml.
DEFAULT_DEMO_INDEX_URL = (
    "https://github.com/maximebarbier01/puls-events-rag/releases/download/demo-index"
)


def get_demo_index_url() -> str:
    """Adresse des fichiers de l'index publié (release GitHub `demo-index`)."""
    return os.environ.get("DEMO_INDEX_URL", DEFAULT_DEMO_INDEX_URL)
