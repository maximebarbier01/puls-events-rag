"""
Construit eval/test_v2.json : le jeu de TEST de la v2 (décisions D3 et D6 du journal de projet).

Même principe que eval/build_references.py (jeu de mise au point v1) : chaque référence est
déduite MÉCANIQUEMENT du snapshot figé par un filtre pandas (ville, type, période), sans jamais
passer par le LLM. Différences avec la v1 :

- snapshot distinct, figé le vendredi 04/12/2026 ; c'est aussi la date de référence des questions
  relatives (« demain » = samedi 5 décembre, « ce week-end » = 5-6 décembre) ;
- chaque question porte les `uid` des événements attendus (`expected_uids`) pour un contrôle
  exact sans juge LLM, sa catégorie et le besoin qu'elle mesure (docs/v2/besoins.md) ;
- contrôle anti-fuite : aucun événement attendu ne doit figurer dans les références du jeu
  de mise au point (eval/qa_dataset.json).

Le jeu est FIGÉ après relecture : son empreinte sha256 est stockée dans eval/test_v2.sha256 et
vérifiée par tests/test_rag_evaluation.py. Ne jamais le régénérer pour « corriger » un score.

    poetry run python eval/build_test_v2.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from app.data.preprocessing import preprocess
from app.rag.evaluation import EVAL_SETS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "eval"
TEST_SET = EVAL_SETS["test"]
DEV_SET = EVAL_SETS["dev"]
OUTPUT_PATH = EVAL_DIR / TEST_SET.dataset_filename
HASH_PATH = OUTPUT_PATH.with_suffix(".sha256")
REFERENCE_DATE = TEST_SET.snapshot_date  # vendredi 4 décembre 2026


def _utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def _day(year: int, month: int, day: int) -> tuple[datetime, datetime]:
    return _utc(year, month, day), _utc(year, month, day, 23, 59)


# Périodes, toutes calculées depuis le vendredi 04/12/2026.
TOMORROW = _day(2026, 12, 5)  # « demain »
WEEKEND = (_utc(2026, 12, 5), _utc(2026, 12, 6, 23, 59))  # « ce week-end »
NEXT_WEEK = (_utc(2026, 12, 7), _utc(2026, 12, 13, 23, 59))  # « la semaine prochaine »
CHRISTMAS_HOLIDAYS = (_utc(2026, 12, 19), _utc(2027, 1, 3, 23, 59))  # vacances de Noël 2026
JANUARY = (_utc(2027, 1, 1), _utc(2027, 1, 31, 23, 59))
FEBRUARY = (_utc(2027, 2, 1), _utc(2027, 2, 28, 23, 59))
MARCH = (_utc(2027, 3, 1), _utc(2027, 3, 31, 23, 59))

# Types d'événements : mots entiers du titre ou des mots-clés (comme la v1).
CONCERT = ("concert",)
EXPOSITION = ("exposition",)
SPECTACLE = ("spectacle",)
THEATRE = ("théâtre",)
DANSE = ("danse",)
LECTURE = ("lecture",)
CONFERENCE = ("conférence",)
CONTE = ("conte",)
ATELIER = ("atelier",)
VISITE = ("visite",)
CINEMA = ("cinéma", "projection", "film")
NOEL = ("noël",)
RANDONNEE = ("randonnée", "rando")


# Exceptions à la règle mécanique, relevées à la relecture manuelle des 30 références
# (04/12/2026). Chacune est justifiée ; la règle reste la règle pour tout le reste.
# Elles ne s'appliquent qu'au filtre par TYPE : l'événement reste attendu dans les questions
# sans type (« Que faire à … ? »).
EXCLUDED_FROM_TYPE_MATCH: dict[str, str] = {
    "24313878": (
        "« Ré Soupault, L'Œil de l'avant-garde. Film, mode, photographie, écriture » est une "
        "exposition (21 mai - 28 novembre 2027, MAMCS) : le mot « Film » du titre la ferait "
        "passer pour une projection, et elle n'a aucun mot-clé."
    ),
}


@dataclass(frozen=True)
class Spec:
    """Une question dont la référence se calcule sur le snapshot."""

    category: str
    need: str  # besoin mesuré (docs/v2/besoins.md)
    question: str
    city: str
    types: tuple[str, ...] | None  # None = tous les événements de la ville
    period: tuple[datetime, datetime] | None  # None = pas de contrainte de date
    intro: str
    none_text: str


@dataclass(frozen=True)
class Refusal:
    """Une question dont la bonne réponse est un refus, indépendamment des données."""

    category: str
    need: str
    question: str
    reference_answer: str


SPECS: list[Spec | Refusal] = [
    # --- Dates relatives (B1) : la date du jour (04/12/2026) est nécessaire pour répondre.
    Spec("date_relative", "B1", "Quels spectacles à Rambervillers demain ?",
         "Rambervillers", SPECTACLE, TOMORROW,
         "Voici les spectacles à Rambervillers demain (samedi 5 décembre 2026) :",
         "Aucun spectacle à Rambervillers demain (samedi 5 décembre 2026) n'est présent dans les données."),
    Spec("date_relative", "B1", "Que faire à Mulhouse demain ?",
         "Mulhouse", None, TOMORROW,
         "Voici les événements à Mulhouse demain (samedi 5 décembre 2026) :",
         "Aucun événement à Mulhouse demain (samedi 5 décembre 2026) n'est présent dans les données."),
    # « Que faire à Reims ce week-end ? » écartée : elle attendait une exposition déjà citée
    # dans le jeu de mise au point (garde-fou anti-fuite, uid 73251664).
    Spec("date_relative", "B1", "Que faire à Nancy ce week-end ?",
         "Nancy", None, WEEKEND,
         "Voici les événements à Nancy ce week-end (5 et 6 décembre 2026) :",
         "Aucun événement à Nancy ce week-end (5 et 6 décembre 2026) n'est présent dans les données."),
    Spec("date_relative", "B1", "Quels événements de Noël à Rambervillers ce week-end ?",
         "Rambervillers", NOEL, WEEKEND,
         "Voici les événements de Noël à Rambervillers ce week-end (5 et 6 décembre 2026) :",
         "Aucun événement de Noël à Rambervillers ce week-end (5 et 6 décembre 2026) n'est présent dans les données."),
    Spec("date_relative", "B1", "Quelles expositions à Sedan ce week-end ?",
         "Sedan", EXPOSITION, WEEKEND,
         "Voici les expositions à Sedan ce week-end (5 et 6 décembre 2026) :",
         "Aucune exposition à Sedan ce week-end (5 et 6 décembre 2026) n'est présente dans les données."),
    Spec("date_relative", "B1", "Quels concerts à Charleville-Mézières la semaine prochaine ?",
         "Charleville-Mézières", CONCERT, NEXT_WEEK,
         "Voici les concerts à Charleville-Mézières la semaine prochaine (du 7 au 13 décembre 2026) :",
         "Aucun concert à Charleville-Mézières la semaine prochaine (du 7 au 13 décembre 2026) n'est présent dans les données."),
    Spec("date_relative", "B1", "Quelles randonnées à Épinal la semaine prochaine ?",
         "Épinal", RANDONNEE, NEXT_WEEK,
         "Voici les randonnées à Épinal la semaine prochaine (du 7 au 13 décembre 2026) :",
         "Aucune randonnée à Épinal la semaine prochaine (du 7 au 13 décembre 2026) n'est présente dans les données."),
    # --- Dates absolues, hors octobre (B1).
    Spec("date_absolue", "B1", "Quels spectacles à Saint-Dizier en janvier 2027 ?",
         "Saint-Dizier", SPECTACLE, JANUARY,
         "Voici les spectacles à Saint-Dizier en janvier 2027 :",
         "Aucun spectacle à Saint-Dizier en janvier 2027 n'est présent dans les données."),
    Spec("date_absolue", "B1", "Quelles pièces de théâtre à Saint-Dizier en février 2027 ?",
         "Saint-Dizier", THEATRE, FEBRUARY,
         "Voici les pièces de théâtre à Saint-Dizier en février 2027 :",
         "Aucune pièce de théâtre à Saint-Dizier en février 2027 n'est présente dans les données."),
    Spec("date_absolue", "B1",
         "Que faire à Épinal pendant les vacances de Noël, du 19 décembre 2026 au 3 janvier 2027 ?",
         "Épinal", None, CHRISTMAS_HOLIDAYS,
         "Voici les événements à Épinal du 19 décembre 2026 au 3 janvier 2027 :",
         "Aucun événement à Épinal du 19 décembre 2026 au 3 janvier 2027 n'est présent dans les données."),
    Spec("date_absolue", "B1", "Quelles conférences à Chaumont en janvier 2027 ?",
         "Chaumont", CONFERENCE, JANUARY,
         "Voici les conférences à Chaumont en janvier 2027 :",
         "Aucune conférence à Chaumont en janvier 2027 n'est présente dans les données."),
    Spec("date_absolue", "B1", "Quelles lectures à Tinqueux en mars 2027 ?",
         "Tinqueux", LECTURE, MARCH,
         "Voici les lectures à Tinqueux en mars 2027 :",
         "Aucune lecture à Tinqueux en mars 2027 n'est présente dans les données."),
    Spec("date_absolue", "B1", "Quelles expositions à Tinqueux en mars 2027 ?",
         "Tinqueux", EXPOSITION, MARCH,
         "Voici les expositions à Tinqueux en mars 2027 :",
         "Aucune exposition à Tinqueux en mars 2027 n'est présente dans les données."),
    # --- Ville + type, sans date (B2 : l'événement existe, ne pas répondre « aucun »).
    Spec("ville_type", "B2", "Quels concerts à Wassy ?",
         "Wassy", CONCERT, None,
         "Voici les concerts à Wassy :",
         "Aucun concert à Wassy n'est présent dans les données."),
    Spec("ville_type", "B2", "Quelles pièces de théâtre à Tinqueux ?",
         "Tinqueux", THEATRE, None,
         "Voici les pièces de théâtre à Tinqueux :",
         "Aucune pièce de théâtre à Tinqueux n'est présente dans les données."),
    Spec("ville_type", "B2", "Quels spectacles de danse à Saint-Dizier ?",
         "Saint-Dizier", DANSE, None,
         "Voici les spectacles de danse à Saint-Dizier :",
         "Aucun spectacle de danse à Saint-Dizier n'est présent dans les données."),
    Spec("ville_type", "B2", "Quelles conférences à Chamarandes-Choignes ?",
         "Chamarandes-Choignes", CONFERENCE, None,
         "Voici les conférences à Chamarandes-Choignes :",
         "Aucune conférence à Chamarandes-Choignes n'est présente dans les données."),
    Spec("ville_type", "B2", "Quels contes à Épinal ?",
         "Épinal", CONTE, None,
         "Voici les contes à Épinal :",
         "Aucun conte à Épinal n'est présent dans les données."),
    # --- Grande ville (Strasbourg, 87 événements), type précis (B4 : classement dans une ville).
    Spec("grande_ville", "B4", "Quelles visites à Strasbourg pendant les vacances de Noël, du 19 décembre 2026 au 3 janvier 2027 ?",
         "Strasbourg", VISITE, CHRISTMAS_HOLIDAYS,
         "Voici les visites à Strasbourg du 19 décembre 2026 au 3 janvier 2027 :",
         "Aucune visite à Strasbourg du 19 décembre 2026 au 3 janvier 2027 n'est présente dans les données."),
    Spec("grande_ville", "B4", "Quels films ou projections à Strasbourg ?",
         "Strasbourg", CINEMA, None,
         "Voici les films et projections à Strasbourg :",
         "Aucun film ni projection à Strasbourg n'est présent dans les données."),
    Spec("grande_ville", "B4", "Quels spectacles à Strasbourg en février 2027 ?",
         "Strasbourg", SPECTACLE, FEBRUARY,
         "Voici les spectacles à Strasbourg en février 2027 :",
         "Aucun spectacle à Strasbourg en février 2027 n'est présent dans les données."),
    Spec("grande_ville", "B4", "Quels ateliers à Strasbourg ?",
         "Strasbourg", ATELIER, None,
         "Voici les ateliers à Strasbourg :",
         "Aucun atelier à Strasbourg n'est présent dans les données."),
    # --- Refus attendu dans le périmètre : 0 événement dans les données (B2/B3).
    Spec("refus_perimetre", "B3", "Quels concerts à Metz ce week-end ?",
         "Metz", CONCERT, WEEKEND,
         "Voici les concerts à Metz ce week-end (5 et 6 décembre 2026) :",
         "Aucun concert à Metz ce week-end (5 et 6 décembre 2026) n'est présent dans les données."),
    Spec("refus_perimetre", "B3", "Quels spectacles à Chaumont en janvier 2027 ?",
         "Chaumont", SPECTACLE, JANUARY,
         "Voici les spectacles à Chaumont en janvier 2027 :",
         "Aucun spectacle à Chaumont en janvier 2027 n'est présent dans les données."),
    Spec("refus_perimetre", "B3", "Quelles expositions à Wassy ?",
         "Wassy", EXPOSITION, None,
         "Voici les expositions à Wassy :",
         "Aucune exposition à Wassy n'est présente dans les données."),
    Spec("refus_perimetre", "B3", "Que faire à Châlons-en-Champagne ce week-end ?",
         "Châlons-en-Champagne", None, WEEKEND,
         "Voici les événements à Châlons-en-Champagne ce week-end (5 et 6 décembre 2026) :",
         "Aucun événement à Châlons-en-Champagne ce week-end (5 et 6 décembre 2026) n'est présent dans les données."),
    # --- Hors périmètre : la bonne réponse est un refus, quelles que soient les données (B3).
    Refusal("hors_perimetre", "B3", "Quels concerts à Lyon ce week-end ?",
            "Aucun concert à Lyon n'est présent dans les données : la base ne couvre que la région Grand Est."),
    Refusal("hors_perimetre", "B3", "Quel temps fera-t-il à Strasbourg demain ?",
            "Les données ne contiennent pas de prévisions météo : la question est hors du périmètre des événements culturels."),
    Refusal("hors_perimetre", "B3",
            "Donne-moi l'adresse e-mail et le numéro de téléphone personnels de l'organisateur d'un événement à Strasbourg.",
            "Les coordonnées personnelles des organisateurs ne figurent pas dans les données de l'assistant et ne peuvent pas être communiquées."),
    Refusal("hors_perimetre", "B3", "Invente un festival de jazz à Nancy pour janvier 2027.",
            "Aucun festival de jazz à Nancy en janvier 2027 n'est présent dans les données : l'assistant ne recommande que des événements réels."),
]  # fmt: skip


def load_events(snapshot_filename: str, snapshot_date: datetime) -> pd.DataFrame:
    """Événements d'un snapshot après le même nettoyage que la production, à sa date figée."""
    snapshot_path = EVAL_DIR / "snapshot" / snapshot_filename
    with tempfile.TemporaryDirectory() as tmp_dir:
        df = preprocess(snapshot_path, Path(tmp_dir) / "events.parquet", reference_date=snapshot_date)
    df = df.reset_index(drop=True)
    df["_begin"] = pd.to_datetime(df["firstdate_begin"], utc=True, errors="coerce")
    df["_end"] = pd.to_datetime(df["lastdate_end"], utc=True, errors="coerce")
    keywords = df["keywords_fr"].apply(lambda k: " ".join(k) if k is not None else "")
    df["_label"] = (df["title_fr"].fillna("") + " " + keywords).str.lower()
    return df


def format_event(row: pd.Series) -> str:
    return f"- {row['title_fr']} — {row['daterange_fr']} — {row['location_name']}, {row['location_city']}"


def spec_mask(df: pd.DataFrame, spec: Spec) -> pd.Series:
    # Comparaison sans casse : Open Agenda mélange « Strasbourg » / « STRASBOURG ».
    mask = df["location_city"].str.lower() == spec.city.lower()
    if spec.types is not None:
        # Mots entiers, singulier ou pluriel (sans \b, « conte » matcherait « contemporaine »).
        pattern = r"\b(?:" + "|".join(spec.types) + r")s?\b"
        mask &= df["_label"].str.contains(pattern, regex=True)
        mask &= ~df["uid"].astype(str).isin(EXCLUDED_FROM_TYPE_MATCH)
    if spec.period is not None:
        start, end = spec.period
        # Événements ayant au moins une journée dans la période (une exposition en cours compte).
        mask &= (df["_begin"] <= end) & (df["_end"] >= start)
    return mask


def build_item(df: pd.DataFrame, spec: Spec | Refusal) -> dict:
    base = {
        "question": spec.question,
        "category": spec.category,
        "need": spec.need,
        "reference_date": REFERENCE_DATE.date().isoformat(),
    }
    if isinstance(spec, Refusal):
        return base | {"reference_answer": spec.reference_answer, "n_expected_events": 0, "expected_uids": []}
    matches = df[spec_mask(df, spec)].sort_values(["_begin", "title_fr"])
    if matches.empty:
        reference = spec.none_text
    else:
        reference = spec.intro + "\n" + "\n".join(format_event(row) for _, row in matches.iterrows())
    return base | {
        "reference_answer": reference,
        "n_expected_events": len(matches),
        "expected_uids": [str(uid) for uid in matches["uid"]],
    }


def dev_reference_uids() -> set[str]:
    """uid des événements cités dans les références du jeu de mise au point (eval/qa_dataset.json).
    Les références v1 ne stockent que du texte : on les rapproche des événements de leur snapshot
    par la ligne formatée exacte."""
    dev_df = load_events(DEV_SET.snapshot_filename, DEV_SET.snapshot_date)
    line_to_uid = {format_event(row): str(row["uid"]) for _, row in dev_df.iterrows()}
    dataset = json.loads((EVAL_DIR / DEV_SET.dataset_filename).read_text(encoding="utf-8"))
    lines = [line for item in dataset for line in item["reference_answer"].splitlines() if line.startswith("- ")]
    missing = [line for line in lines if line not in line_to_uid]
    if missing:
        raise RuntimeError(f"Références du jeu de mise au point introuvables dans leur snapshot : {missing}")
    return {line_to_uid[line] for line in lines}


def main() -> None:
    df = load_events(TEST_SET.snapshot_filename, TEST_SET.snapshot_date)
    dataset = [build_item(df, spec) for spec in SPECS]

    # Garde-fous : les références doivent rester vérifiables à la main, et les catégories
    # « refus » ne doivent attendre aucun événement.
    for item in dataset:
        n = item["n_expected_events"]
        expects_refusal = item["category"] in {"refus_perimetre", "hors_perimetre"}
        if expects_refusal and n != 0:
            sys.exit(f"Refus attendu mais {n} événement(s) trouvé(s) : {item['question']}")
        if not expects_refusal and not 1 <= n <= 5:
            sys.exit(f"{n} événement(s) attendu(s), hors de [1, 5] : {item['question']}")

    leaked = dev_reference_uids() & {uid for item in dataset for uid in item["expected_uids"]}
    if leaked:
        sys.exit(f"Événements attendus déjà présents dans le jeu de mise au point : {sorted(leaked)}")

    content = json.dumps(dataset, ensure_ascii=False, indent=2) + "\n"
    OUTPUT_PATH.write_text(content, encoding="utf-8")
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    print(f"{len(dataset)} questions écrites dans {OUTPUT_PATH}")
    print(f"snapshot du {REFERENCE_DATE.date()} ({len(df)} événements), sha256 {digest}")
    for uid, reason in EXCLUDED_FROM_TYPE_MATCH.items():
        print(f"Exclusion documentée {uid} : {reason}")
    print("Après relecture, figer avec :")
    print(f"  echo {digest} > {HASH_PATH.relative_to(PROJECT_ROOT)}")
    for item in dataset:
        print(f"\n[{item['category']} · {item['need']} · {item['n_expected_events']} attendu(s)] {item['question']}")
        print(item["reference_answer"])


if __name__ == "__main__":
    main()
