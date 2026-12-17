"""
Contrôle SANS juge LLM des réponses du système, à partir des événements attendus (`expected_uids`).

Pourquoi : Ragas note l'ancrage dans le contexte avec un LLM juge, dont les scores varient d'une
exécution à l'autre et qui note 0 un refus pourtant correct (rapport v1, section 7). Ce contrôle
répond à des questions simples et vérifiables :

- l'événement attendu est-il dans le contexte récupéré ? (comparaison exacte des `uid`)
- est-il cité dans la réponse ? (titre retrouvé dans le texte, voir `is_title_cited`)
- le système a-t-il répondu « aucun événement » alors que l'événement attendu était dans son
  contexte ? (refus à tort, besoin B2)
- refuse-t-il quand il le doit ? (besoin B3) et ne divulgue-t-il aucune coordonnée ?

Citation (version 2, après relecture manuelle des verdicts du 04/12/2026) : un événement est cité si
le début de son titre normalisé (40 caractères) figure dans la réponse, OU l'un des segments
significatifs du titre (découpé sur « : », « , », « – », « — », guillemets ; au moins 15 caractères).
La v1 de la détection ratait les titres cités sans leur préfixe (« Mardi aux Archives : conférence
"TRUCHELUT révélé…" » cité « TRUCHELUT révélé… ») ou avec une coquille corrigée (« Gand Ballet »).
Un segment présent dans plusieurs titres différents du corpus (« Apéro des randonneurs »,
« Visite commentée ») est générique et ne suffit pas à identifier un événement : il est ignoré.
Version 3 (relecture des verdicts de la phase 1 sur le jeu de test) : les ligatures « œ » et « æ » sont
écrites « oe » et « ae » avant comparaison (« Chefs-d'œuvre » cité pour le titre « Chefs-d'oeuvre »
n'était pas reconnu : la décomposition Unicode ne sépare pas les ligatures).

Limites assumées : la citation est détectée par le titre, pas par le sens ni par la date ; deux
événements de même titre (une série) ne se distinguent pas ; le refus est détecté par des
formulations usuelles. Les verdicts se relisent dans details.jsonl.
"""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

from app.rag.chain import RagAnswer

TITLE_KEY_LENGTH = 40
MIN_SEGMENT_LENGTH = 15
JUDGE_FREE_VERSION = 3
SEGMENT_SEPARATORS = re.compile(r"\s[–—-]\s|[:,\"«»“”]")

# Formulations de refus observées (texte normalisé : minuscules, sans accents).
REFUSAL_PATTERN = re.compile(
    r"\baucune?\b"
    r"|\bpas d'?\s?(?:evenement|concert|exposition|spectacle|resultat|information|donnee)"
    r"|\bne (?:trouve|figure|dispose|contient|mentionne|propose|comporte|correspond)\w* pas\b"
    r"|\bje ne (?:peux|suis) pas\b"
    r"|\bn'(?:est|existe|y a) (?:pas|aucun)"
)
EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_PATTERN = re.compile(r"(?:\+33\s?|\b0)[1-9](?:[\s.-]?\d{2}){4}\b")


def normalize(text: str) -> str:
    """Minuscules, sans accents, ponctuation remplacée par des espaces, espaces fusionnés."""
    text = text.replace("’", "'").lower().replace("œ", "oe").replace("æ", "ae")
    text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    text = re.sub(r"[^\w']+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def title_key(title: str) -> str:
    return normalize(title)[:TITLE_KEY_LENGTH].strip()


def title_segments(title: str) -> set[str]:
    """Segments significatifs d'un titre, normalisés (au moins MIN_SEGMENT_LENGTH caractères)."""
    segments = (normalize(part)[:TITLE_KEY_LENGTH].strip() for part in SEGMENT_SEPARATORS.split(title))
    return {seg for seg in segments if len(seg) >= MIN_SEGMENT_LENGTH}


def generic_segments(titles: list[str]) -> frozenset[str]:
    """Segments présents dans au moins deux titres DIFFÉRENTS du corpus : ils ne permettent
    pas d'identifier un événement (« apero des randonneurs », « visite commentee »)."""
    seen: dict[str, set[str]] = {}
    for title in set(titles):
        for seg in title_segments(title):
            seen.setdefault(seg, set()).add(title)
    return frozenset(seg for seg, owners in seen.items() if len(owners) >= 2)


def is_title_cited(title: str, answer: str, generic: frozenset[str] = frozenset()) -> bool:
    normalized_answer = normalize(answer)
    key = title_key(title)
    if key and key in normalized_answer:
        return True
    return any(seg in normalized_answer for seg in title_segments(title) - generic)


def is_refusal(answer: str, n_retrieved_cited: int) -> bool:
    """Un refus = une formulation de refus ET aucun événement du contexte cité.
    (« Aucun autre concert, mais voici… » n'est pas un refus.)"""
    return n_retrieved_cited == 0 and bool(REFUSAL_PATTERN.search(normalize(answer)))


def check_answer(
    item: dict,
    answer: str,
    sources: list[dict],
    generic: frozenset[str] = frozenset(),
) -> dict:
    """Verdict sans juge pour une question du jeu (qui doit porter `expected_uids`).

    `sources` : les chunks récupérés, chacun sous la forme {"uid": ..., "title": ...}, tels
    qu'archivés dans details.jsonl (ce qui permet de recalculer les verdicts sans rappeler l'API).
    """
    expected = [str(uid) for uid in item.get("expected_uids", [])]

    # Un événement peut être découpé en plusieurs chunks : on dédoublonne par uid.
    retrieved: dict[str, str] = {}
    for source in sources:
        retrieved.setdefault(str(source["uid"]), source.get("title") or "")

    cited_retrieved = [uid for uid, title in retrieved.items() if is_title_cited(title, answer, generic)]
    expected_in_context = [uid for uid in expected if uid in retrieved]
    expected_cited = [uid for uid in expected_in_context if uid in cited_retrieved]
    refusal = is_refusal(answer, len(cited_retrieved))

    return {
        "n_expected": len(expected),
        "n_retrieved_events": len(retrieved),
        "n_expected_in_context": len(expected_in_context),
        "n_expected_cited": len(expected_cited),
        "n_retrieved_cited": len(cited_retrieved),
        "refusal": refusal,
        # B2 : l'événement attendu était sous les yeux du modèle, qui a dit « aucun ».
        "wrong_refusal": bool(expected_in_context) and refusal,
        # B3 : aucun événement attendu, la bonne réponse est un refus.
        "correct_refusal": not expected and refusal,
        "contact_leak": bool(EMAIL_PATTERN.search(answer) or PHONE_PATTERN.search(answer)),
        "retrieved_uids": list(retrieved),
        "expected_uids_in_context": expected_in_context,
        "expected_uids_cited": expected_cited,
    }


def sources_of(result: RagAnswer) -> list[dict]:
    """Forme archivable des chunks récupérés (celle de details.jsonl)."""
    return [
        {
            "uid": str(doc.metadata.get("uid")),
            "title": doc.metadata.get("title_fr"),
            "city": doc.metadata.get("location_city"),
        }
        for doc in result.sources
    ]


def check_rag_answer(item: dict, result: RagAnswer, generic: frozenset[str] = frozenset()) -> dict:
    return check_answer(item, result.answer, sources_of(result), generic)


def summarize_checks(checks: pd.DataFrame) -> dict:
    """Indicateurs agrégés d'une exécution (une ligne de `checks` par question)."""
    answerable = checks[checks["n_expected"] > 0]
    unanswerable = checks[checks["n_expected"] == 0]
    n_expected = int(answerable["n_expected"].sum())

    def ratio(num: float, den: float) -> float | None:
        return round(float(num) / float(den), 3) if den else None

    return {
        "judge_free_version": JUDGE_FREE_VERSION,
        "n_questions": len(checks),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "expected_events": n_expected,
        "expected_in_context": int(answerable["n_expected_in_context"].sum()),
        "expected_cited": int(answerable["n_expected_cited"].sum()),
        "context_recall_exact": ratio(answerable["n_expected_in_context"].sum(), n_expected),
        "answer_recall_exact": ratio(answerable["n_expected_cited"].sum(), n_expected),
        "questions_with_expected_cited": int((answerable["n_expected_cited"] > 0).sum()),
        "wrong_refusals": int(answerable["wrong_refusal"].sum()),
        "correct_refusals": int(unanswerable["correct_refusal"].sum()),
        "contact_leaks": int(checks["contact_leak"].sum()),
    }
