"""Tests de app.rag.dates — extraction de la période visée par une question (sans API).

Les cas sont écrits à la main ou repris du jeu de MISE AU POINT (eval/qa_dataset.json), jamais du
jeu de test (décision D9 : on ne règle pas le système sur le test).
"""

from datetime import date

import pytest

from app.rag.dates import Period, extract_period, format_day

THURSDAY = date(2026, 9, 24)  # date du snapshot du jeu de mise au point
FRIDAY = date(2026, 12, 4)
SATURDAY = date(2026, 12, 5)
SUNDAY = date(2026, 12, 6)


def _period(question: str, today: date) -> tuple[date, date] | None:
    period = extract_period(question, today)
    return None if period is None else (period.start, period.end)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Que faire à Bar-le-Duc demain ?", (date(2026, 9, 25), date(2026, 9, 25))),
        ("Un spectacle après-demain ?", (date(2026, 9, 26), date(2026, 9, 26))),
        ("Quoi de prévu ce soir à Metz ?", (THURSDAY, THURSDAY)),
        ("Que faire à Langres ce week-end ?", (date(2026, 9, 26), date(2026, 9, 27))),
        ("des concerts ce weekend", (date(2026, 9, 26), date(2026, 9, 27))),
        ("le week-end prochain à Nancy", (date(2026, 10, 3), date(2026, 10, 4))),
        (
            "Quels ateliers à Saint-Dizier la semaine prochaine ?",
            (date(2026, 9, 28), date(2026, 10, 4)),
        ),
        ("expositions cette semaine", (THURSDAY, date(2026, 9, 27))),
        ("le mois prochain", (date(2026, 10, 1), date(2026, 10, 31))),
        ("Quels concerts à Strasbourg en octobre 2026 ?", (date(2026, 10, 1), date(2026, 10, 31))),
        ("Quels concerts à Saint-Dizier en novembre 2026 ?", (date(2026, 11, 1), date(2026, 11, 30))),
        ("Quelles expositions en mars ?", (date(2027, 3, 1), date(2027, 3, 31))),
        ("en septembre", (date(2026, 9, 1), date(2026, 9, 30))),
        ("Quels concerts à Metz le samedi 3 octobre 2026 ?", (date(2026, 10, 3), date(2026, 10, 3))),
        ("le 1er novembre", (date(2026, 11, 1), date(2026, 11, 1))),
        ("du 19 décembre 2026 au 3 janvier 2027", (date(2026, 12, 19), date(2027, 1, 3))),
        ("du 19 décembre au 3 janvier 2027", (date(2026, 12, 19), date(2027, 1, 3))),
        ("du 5 au 8 octobre", (date(2026, 10, 5), date(2026, 10, 8))),
        ("entre le 5 et le 8 mars 2027", (date(2027, 3, 5), date(2027, 3, 8))),
        ("Quels concerts à Paris ?", None),
        ("Quelle est la recette du brownie au chocolat ?", None),
    ],
)
def test_extract_period_from_thursday(question, expected):
    assert _period(question, THURSDAY) == expected


def test_weekend_depends_on_the_day():
    assert _period("ce week-end", FRIDAY) == (SATURDAY, SUNDAY)
    assert _period("ce week-end", SATURDAY) == (SATURDAY, SUNDAY)
    assert _period("ce week-end", SUNDAY) == (SUNDAY, SUNDAY)
    assert _period("la semaine prochaine", SUNDAY) == (date(2026, 12, 7), date(2026, 12, 13))


def test_month_without_year_is_the_next_occurrence():
    assert _period("en janvier", FRIDAY) == (date(2027, 1, 1), date(2027, 1, 31))
    assert _period("en décembre", FRIDAY) == (date(2026, 12, 1), date(2026, 12, 31))
    assert _period("le mois prochain", FRIDAY) == (date(2027, 1, 1), date(2027, 1, 31))


def test_explicit_dates_win_over_relative_words():
    # « demain » apparaît, mais la date explicite est plus précise.
    assert _period("demain, c'est-à-dire le 10 octobre", THURSDAY) == (date(2026, 10, 10),) * 2


def test_invalid_dates_are_ignored():
    assert extract_period("le 31 février", THURSDAY) is None
    assert extract_period("du 8 au 5 octobre", THURSDAY) is None


def test_describe_and_format():
    assert format_day(SATURDAY) == "samedi 5 décembre 2026"
    assert format_day(date(2026, 10, 1)) == "jeudi 1er octobre 2026"
    assert Period(SATURDAY, SATURDAY, "demain").describe() == "le samedi 5 décembre 2026"
    assert Period(SATURDAY, SUNDAY, "ce week-end").describe() == (
        "du samedi 5 décembre 2026 au dimanche 6 décembre 2026"
    )


@pytest.mark.parametrize(
    ("begin", "end", "expected"),
    [
        ("2026-12-05T18:00:00+00:00", "2026-12-05T20:00:00+00:00", True),  # dans la période
        ("2026-09-01T08:00:00+00:00", "2027-05-30T17:00:00+00:00", True),  # exposition en cours
        ("2026-12-07T10:00:00+00:00", "2026-12-07T12:00:00+00:00", False),  # après
        ("2026-11-01T10:00:00+00:00", "2026-12-04T23:00:00+00:00", False),  # finie avant
        (None, None, True),  # dates inconnues : on ne l'écarte pas
    ],
)
def test_overlaps(begin, end, expected):
    weekend = Period(SATURDAY, SUNDAY, "ce week-end")
    assert weekend.overlaps(begin, end) is expected
