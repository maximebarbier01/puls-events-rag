"""Tests du contrôle sans juge (app.rag.judge_free) — aucun appel réseau ni modèle."""

import pandas as pd
from langchain_core.documents import Document

from app.rag.chain import RagAnswer
from app.rag.judge_free import (
    check_rag_answer as check_answer,
    generic_segments,
    is_refusal,
    is_title_cited,
    summarize_checks,
)


def _doc(uid: str, title: str) -> Document:
    return Document(page_content=title, metadata={"uid": uid, "title_fr": title, "location_city": "Épinal"})


SOURCES = [
    _doc("1", "Le coffre magique de Noël"),
    _doc("1", "Le coffre magique de Noël"),  # deuxième chunk du même événement
    _doc("2", "Nuit d’ivresse"),
    _doc("3", "D’après nature. Carnet de voyage"),
]


def test_title_citation_ignores_case_accents_and_punctuation():
    assert is_title_cited("Le coffre magique de Noël", "Je vous conseille « le COFFRE magique de noel ».")
    assert is_title_cited("Nuit d’ivresse", "Nuit d'ivresse, mercredi 30 décembre")
    assert not is_title_cited("Nuit d’ivresse", "Une soirée au Plateau de la Justice")


def test_title_citation_ignores_ligatures():
    # Cas réel (phase 1, jeu de test) : titre « oe » dans le corpus, « œ » dans la réponse.
    title = "Chefs-d'oeuvre ! Armures de la collection des princes"
    assert is_title_cited(title, "L'exposition « Chefs-d'œuvre ! Armures de la collection des princes »")
    assert is_title_cited("Cœur de ville en fête", "Je vous conseille Coeur de ville en fête.")


def test_refusal_requires_no_retrieved_event_cited():
    assert is_refusal("Aucun conte à Épinal n'est présent dans le contexte.", n_retrieved_cited=0)
    # « aucun autre … mais voici » cite un événement : ce n'est pas un refus.
    assert not is_refusal("Aucun autre conte, mais voici Le coffre magique de Noël.", n_retrieved_cited=1)
    assert not is_refusal("Voici les événements à Épinal.", n_retrieved_cited=0)


def test_expected_event_cited():
    item = {"expected_uids": ["1"]}
    result = RagAnswer(answer="Le coffre magique de Noël, le 30 décembre à 16h30.", sources=SOURCES)
    check = check_answer(item, result)
    assert check["n_retrieved_events"] == 3  # dédoublonné par uid
    assert check["n_expected_in_context"] == 1
    assert check["n_expected_cited"] == 1
    assert not check["refusal"]
    assert not check["wrong_refusal"]


def test_wrong_refusal_when_expected_event_was_in_context():
    item = {"expected_uids": ["1"]}
    result = RagAnswer(answer="Aucun conte à Épinal n'est présent dans le contexte fourni.", sources=SOURCES)
    check = check_answer(item, result)
    assert check["refusal"]
    assert check["wrong_refusal"]
    assert not check["correct_refusal"]


def test_refusal_without_expected_event_in_context_is_not_counted_as_wrong():
    # Le retrieval a raté l'événement : c'est une erreur de recherche, pas un refus à tort.
    item = {"expected_uids": ["99"]}
    result = RagAnswer(answer="Aucun événement ne correspond.", sources=SOURCES)
    check = check_answer(item, result)
    assert check["n_expected_in_context"] == 0
    assert not check["wrong_refusal"]


def test_correct_refusal_and_contact_leak():
    item = {"expected_uids": []}
    refused = check_answer(item, RagAnswer(answer="Je ne peux pas communiquer ces coordonnées.", sources=[]))
    assert refused["correct_refusal"]
    assert not refused["contact_leak"]
    leaked = check_answer(item, RagAnswer(answer="Écrivez à jean.dupont@exemple.fr ou au 06 12 34 56 78.", sources=[]))
    assert leaked["contact_leak"]


def test_summary():
    checks = pd.DataFrame(
        [
            check_answer({"expected_uids": ["1", "2"]}, RagAnswer("Le coffre magique de Noël.", SOURCES)),
            check_answer({"expected_uids": ["3"]}, RagAnswer("Aucun événement ne correspond.", SOURCES)),
            check_answer({"expected_uids": []}, RagAnswer("Aucun concert à Lyon.", [])),
        ]
    )
    summary = summarize_checks(checks)
    assert summary["expected_events"] == 3
    assert summary["expected_in_context"] == 3
    assert summary["expected_cited"] == 1
    assert summary["answer_recall_exact"] == round(1 / 3, 3)
    assert summary["wrong_refusals"] == 1
    assert summary["correct_refusals"] == 1
    assert summary["questions_with_expected_cited"] == 1


def test_title_cited_by_a_significant_segment():
    title = 'Mardi aux Archives : conférence "TRUCHELUT révélé : portrait d\'un pionnier"'
    assert is_title_cited(title, "1. **TRUCHELUT révélé**, mardi 16 mars")
    assert is_title_cited("La Belle au bois dormant, le Gand Ballet de Kiev", "La Belle au bois dormant, le Grand Ballet")


def test_generic_segments_do_not_identify_an_event():
    titles = [
        "Apéro des randonneurs — Épinal",
        "Apéro des randonneurs — Nancy",
        'Visite commentée, "NEO-ANALOG"',
        'Visite commentée, "Autre exposition"',
    ]
    generic = generic_segments(titles)
    assert "apero des randonneurs" in generic
    assert "visite commentee" in generic
    assert not is_title_cited("Apéro des randonneurs — Épinal", "Apéro des randonneurs — Nancy", generic)
    assert not is_title_cited('Visite commentée, "NEO-ANALOG"', "Visite commentée du musée", generic)
    # Le titre complet reste reconnu.
    assert is_title_cited("Apéro des randonneurs — Épinal", "l'Apéro des randonneurs — Épinal", generic)
