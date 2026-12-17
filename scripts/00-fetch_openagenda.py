"""
Récupérer les événements bruts d'Open Agenda à venir pour la région cible
et les enregistrer dans le répertoire data/raw/.

La même fonction sert au rafraîchissement automatique de la démo (app/core/refresh.py).
"""

from pathlib import Path

from app.core.refresh import REGION, fetch_upcoming_events
from app.data.fetch import save_events

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "data/raw/evenements-publics-openagenda.parquet"


def main() -> None:
    print(f"Récupération des événements à venir pour la région {REGION!r}...")
    df = fetch_upcoming_events(REGION)
    print(f"Récupération de {len(df)} lignes, enregistré sur {OUTPUT_PATH}")
    save_events(df, OUTPUT_PATH)


if __name__ == "__main__":
    main()
