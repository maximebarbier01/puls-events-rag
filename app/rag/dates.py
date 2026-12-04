"""
Extraire la période visée par une question (« demain », « ce week-end », « en janvier 2027 »…).

Pourquoi (besoin B1, docs/v2/besoins.md) : la v1 ne connaissait pas la date du jour et ne filtrait
pas par date. Mesuré sur le jeu de test : « demain » interprété comme le 14 décembre, « ce
week-end » comme le 13-14 décembre 2025, et seulement 1 à 2 questions à date relative sur 7
réussies.

Choix (option B, phase 1) : des RÈGLES déterministes plutôt qu'un appel LLM — gratuites, testables
sans API, explicables. Une formulation non reconnue renvoie None : la recherche reste alors celle de
la v1 (pas de régression). La date de référence (« aujourd'hui ») est toujours FOURNIE : date du
snapshot en évaluation, date du jour en production.

Conventions (les mêmes que les références des jeux d'évaluation) :
- une période couvre des journées entières, de 00:00 à 23:59 (UTC) ;
- « ce week-end » = samedi et dimanche qui viennent (le samedi même si l'on est samedi, le dimanche
  seul si l'on est dimanche) ; « le week-end prochain » = celui d'après ;
- « la semaine prochaine » = du lundi au dimanche suivants ;
- un mois sans année = sa prochaine occurrence (« en janvier » posé en décembre → janvier suivant).

Priorité, de la plus précise à la plus vague : plage explicite (« du … au … ») > jour explicite
(« le 10 octobre ») > mois (« en janvier 2027 ») > expression relative (« demain »).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

MONTHS = {
    "janvier": 1,
    "fevrier": 2,
    "mars": 3,
    "avril": 4,
    "mai": 5,
    "juin": 6,
    "juillet": 7,
    "aout": 8,
    "septembre": 9,
    "octobre": 10,
    "novembre": 11,
    "decembre": 12,
}
MONTH_NAMES_FR = [
    "janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre",
]  # fmt: skip
WEEKDAY_NAMES_FR = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]

_MONTH = r"(janvier|fevrier|mars|avril|mai|juin|juillet|aout|septembre|octobre|novembre|decembre)"
_WEEKDAY = r"(?:(?:lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche)\s+)?"
_DAY = r"(1er|[12]\d|3[01]|0?[1-9])"
_YEAR = r"(?:\s+(20\d\d))?"

# « du 19 décembre 2026 au 3 janvier 2027 », « du 19 au 23 décembre », « entre le 5 et le 8 mars »
RANGE_PATTERN = re.compile(
    rf"\b(?:du|entre le)\s+{_WEEKDAY}{_DAY}(?:\s+{_MONTH}{_YEAR})?"
    rf"\s+(?:au|et le)\s+{_WEEKDAY}{_DAY}\s+{_MONTH}{_YEAR}\b"
)
# « le 10 octobre », « samedi 10 octobre 2026 »
DAY_PATTERN = re.compile(rf"\b{_WEEKDAY}{_DAY}\s+{_MONTH}{_YEAR}\b")
# « en janvier 2027 », « en mars », « janvier 2027 »
MONTH_PATTERN = re.compile(rf"\b(?:(?:en|au mois de|pour|courant)\s+){_MONTH}{_YEAR}\b|\b{_MONTH}\s+(20\d\d)\b")


@dataclass(frozen=True)
class Period:
    """Période visée par une question : journées entières de `start` à `end` (incluses)."""

    start: date
    end: date
    expression: str  # le morceau de question reconnu, pour la traçabilité

    @property
    def start_dt(self) -> datetime:
        return datetime.combine(self.start, time.min, tzinfo=timezone.utc)

    @property
    def end_dt(self) -> datetime:
        return datetime.combine(self.end, time(23, 59, 59), tzinfo=timezone.utc)

    def describe(self) -> str:
        """Période en toutes lettres pour le prompt : « le samedi 5 décembre 2026 »,
        « du samedi 5 au dimanche 6 décembre 2026 »."""
        if self.start == self.end:
            return f"le {format_day(self.start)}"
        return f"du {format_day(self.start)} au {format_day(self.end)}"

    def overlaps(self, first_begin: str | None, last_end: str | None) -> bool:
        """L'événement (dates ISO des métadonnées) a-t-il au moins une journée dans la période ?
        Un événement aux dates inconnues est conservé (on ne l'écarte pas sur une absence)."""
        try:
            begin = datetime.fromisoformat(first_begin) if first_begin else None
            end = datetime.fromisoformat(last_end) if last_end else None
        except ValueError:
            return True
        if begin is not None and begin > self.end_dt:
            return False
        if end is not None and end < self.start_dt:
            return False
        return True


def format_day(day: date) -> str:
    """« samedi 5 décembre 2026 »"""
    day_number = "1er" if day.day == 1 else str(day.day)
    return f"{WEEKDAY_NAMES_FR[day.weekday()]} {day_number} {MONTH_NAMES_FR[day.month - 1]} {day.year}"


def _normalize(text: str) -> str:
    text = text.replace("’", "'").lower()
    text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", text)


def _day_number(token: str) -> int:
    return 1 if token == "1er" else int(token)


def _next_month_occurrence(month: int, today: date) -> int:
    """Année de la prochaine occurrence d'un mois donné sans année."""
    return today.year if month >= today.month else today.year + 1


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:  # « 31 février »
        return None


def _last_day_of_month(year: int, month: int) -> date:
    first_next = date(year + (month == 12), month % 12 + 1, 1)
    return first_next - timedelta(days=1)


def _explicit_range(text: str, today: date) -> Period | None:
    match = RANGE_PATTERN.search(text)
    if not match:
        return None
    day1, month1, year1, day2, month2, year2 = match.groups()
    month2_n = MONTHS[month2]
    year2_n = int(year2) if year2 else _next_month_occurrence(month2_n, today)
    month1_n = MONTHS[month1] if month1 else month2_n
    if year1:
        year1_n = int(year1)
    else:  # « du 19 décembre au 3 janvier 2027 » : le début est l'année d'avant
        year1_n = year2_n - 1 if month1_n > month2_n else year2_n
    start = _safe_date(year1_n, month1_n, _day_number(day1))
    end = _safe_date(year2_n, month2_n, _day_number(day2))
    if start is None or end is None or start > end:
        return None
    return Period(start, end, match.group(0))


def _explicit_day(text: str, today: date) -> Period | None:
    match = DAY_PATTERN.search(text)
    if not match:
        return None
    day, month, year = match.groups()
    month_n = MONTHS[month]
    year_n = int(year) if year else _next_month_occurrence(month_n, today)
    day_date = _safe_date(year_n, month_n, _day_number(day))
    if day_date is None:
        return None
    return Period(day_date, day_date, match.group(0))


def _month(text: str, today: date) -> Period | None:
    match = MONTH_PATTERN.search(text)
    if not match:
        return None
    month, year, month_alt, year_alt = match.groups()
    month_n = MONTHS[month or month_alt]
    year_s = year or year_alt
    year_n = int(year_s) if year_s else _next_month_occurrence(month_n, today)
    start = date(year_n, month_n, 1)
    return Period(start, _last_day_of_month(year_n, month_n), match.group(0))


def _relative(text: str, today: date) -> Period | None:
    def found(pattern: str) -> str | None:
        match = re.search(pattern, text)
        return match.group(0) if match else None

    if expr := found(r"\bapres[- ]demain\b"):
        day = today + timedelta(days=2)
        return Period(day, day, expr)
    if expr := found(r"\bdemain\b"):
        day = today + timedelta(days=1)
        return Period(day, day, expr)
    if expr := found(r"\b(?:aujourd'hui|ce soir|ce matin|cet apres[- ]midi)\b"):
        return Period(today, today, expr)
    if expr := found(r"\b(?:le |ce )?(?:week[- ]?end|we) prochain\b|\bprochain (?:week[- ]?end|we)\b"):
        saturday = _coming_saturday(today) + timedelta(days=7)
        return Period(saturday, saturday + timedelta(days=1), expr)
    if expr := found(r"\bce (?:week[- ]?end|we)\b"):
        if today.weekday() == 6:  # dimanche : il ne reste que dimanche
            return Period(today, today, expr)
        saturday = _coming_saturday(today)
        return Period(saturday, saturday + timedelta(days=1), expr)
    if expr := found(r"\b(?:la )?semaine prochaine\b"):
        monday = today + timedelta(days=7 - today.weekday())
        return Period(monday, monday + timedelta(days=6), expr)
    if expr := found(r"\bcette semaine\b"):
        return Period(today, today + timedelta(days=6 - today.weekday()), expr)
    if expr := found(r"\b(?:le )?mois prochain\b"):
        year, month = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
        return Period(date(year, month, 1), _last_day_of_month(year, month), expr)
    if expr := found(r"\bce mois(?:-ci)?\b"):
        return Period(today, _last_day_of_month(today.year, today.month), expr)
    return None


def _coming_saturday(today: date) -> date:
    """Samedi de la semaine en cours (aujourd'hui si l'on est samedi)."""
    return today + timedelta(days=(5 - today.weekday()) % 7)


def extract_period(question: str, today: date) -> Period | None:
    """Période visée par la question, ou None si aucune expression de date n'est reconnue."""
    text = _normalize(question)
    if RANGE_PATTERN.search(text) and _explicit_range(text, today) is None:
        # Plage explicite mais invalide (« du 8 au 5 octobre ») : on ne devine pas.
        return None
    for extractor in (_explicit_range, _explicit_day, _month, _relative):
        period = extractor(text, today)
        if period is not None:
            return period
    return None
