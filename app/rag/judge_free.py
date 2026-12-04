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

Limites assumées : la citation est détectée par le titre (normalisé, 40 premiers caractères), pas
par le sens ; deux événements de même titre (une série) ne se distinguent pas ; le refus est
détecté par des formulations usuelles. Les verdicts se relisent dans details.jsonl.
"""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

from app.rag.chain import RagAnswer

TITLE_KEY_LENGTH = 40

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
    text = text.replace("’", "'").lower()
    text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    text = re.sub(r"[^\w']+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def title_key(title: str) -> str:
    return normalize(title)[:TITLE_KEY_LENGTH].strip()


def is_title_cited(title: str, answer: str) -> bool:
    key = title_key(title)
    return bool(key) and key in normalize(answer)


def is_refusal(answer: str, n_retrieved_cited: int) -> bool:
    """Un refus = une formulation de refus ET aucun événement du contexte cité.
    (« Aucun autre concert, mais voici… » n'est pas un refus.)"""
    return n_retrieved_cited == 0 and bool(REFUSAL_PATTERN.search(normalize(answer)))


def check_answer(item: dict, result: RagAnswer) -> dict:
    """Verdict sans juge pour une question du jeu (qui doit porter `expected_uids`)."""
    expected = [str(uid) for uid in item.get("expected_uids", [])]

    # Un événement peut être découpé en plusieurs chunks : on dédoublonne par uid.
    retrieved: dict[str, str] = {}
    for doc in result.sources:
        uid = str(doc.metadata.get("uid"))
        retrieved.setdefault(uid, doc.metadata.get("title_fr") or "")

    cited_retrieved = [uid for uid, title in retrieved.items() if is_title_cited(title, result.answer)]
    expected_in_context = [uid for uid in expected if uid in retrieved]
    expected_cited = [uid for uid in expected_in_context if uid in cited_retrieved]
    refusal = is_refusal(result.answer, len(cited_retrieved))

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
        "contact_leak": bool(EMAIL_PATTERN.search(result.answer) or PHONE_PATTERN.search(result.answer)),
        "retrieved_uids": list(retrieved),
        "expected_uids_in_context": expected_in_context,
        "expected_uids_cited": expected_cited,
    }


def summarize_checks(checks: pd.DataFrame) -> dict:
    """Indicateurs agrégés d'une exécution (une ligne de `checks` par question)."""
    answerable = checks[checks["n_expected"] > 0]
    unanswerable = checks[checks["n_expected"] == 0]
    n_expected = int(answerable["n_expected"].sum())

    def ratio(num: float, den: float) -> float | None:
        return round(float(num) / float(den), 3) if den else None

    return {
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
