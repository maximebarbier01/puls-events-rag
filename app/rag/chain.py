"""Récupérer les événements pertinents dans FAISS et générer une réponse avec Mistral."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStore
from langchain_mistralai import ChatMistralAI

from app.rag.dates import Period, extract_period, format_day


# Paramètres par défaut du modèle et de la recherche
# Version DATÉE, pas « -latest » : l'alias « mistral-small-latest » change de modèle avec le temps
# (décision D14, phase 1 bis). « mistral-small-2603 » est le modèle visé par l'alias au 04/12/2026.
DEFAULT_MODEL = "mistral-small-2603"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_K = 10
# v2, phase 1 : donner la date du jour et la période au modèle ? (tranché par l'A/B sur le jeu dev)
DEFAULT_DATE_IN_PROMPT = True
# Contexte quand aucun événement ne correspond à la ville et à la période demandées.
NO_EVENT_CONTEXT = "Aucun événement de la base ne correspond à cette recherche."


# Instructions données au modèle pour cadrer la réponse.
# v2, phase 2 : plusieurs versions de la consigne, comparées sur le jeu dev (décision D16).
# Chaque version est figée une fois mesurée : on en ajoute une nouvelle plutôt que de la modifier.
_PROMPT_HEADER = """Tu es l'assistant culturel de Puls-Events. Tu recommandes des \
événements culturels à partir du contexte fourni ci-dessous, extrait de notre base \
d'événements.

Règles :
- Réponds uniquement à partir des événements listés dans le contexte, ne dis rien qui \
n'y figure pas.
- Cite les informations utiles pour chaque événement mentionné : titre, dates, lieu.
"""
_RULE_REFUSAL_V1 = """- Si aucun événement du contexte ne correspond réellement à la question, dis-le \
clairement plutôt que d'inventer une réponse.
"""
# Phase 2 : refus NET (option A, décidée le 05/12/2026). Mesuré en phase 1 : quand rien ne
# correspond, le modèle disait « aucun » puis proposait d'autres événements (« refus + suggestions »).
_RULE_REFUSAL_NET = """- Si aucun événement du contexte ne correspond réellement à la question (type \
d'événement, lieu et date demandés), ou si la question ne porte pas sur un événement culturel, \
réponds seulement, en une phrase, que tu n'as trouvé aucun événement correspondant : ne propose \
alors aucun autre événement ni aucune alternative.
"""
# Phase 2 : exhaustivité. Mesuré en phase 1 : des événements attendus présents dans le contexte
# étaient omis de réponses par ailleurs correctes (Langres ce week-end, Strasbourg demain).
_RULE_EXHAUSTIVE = """- Cite tous les événements du contexte qui correspondent à la question, sans en \
omettre aucun.
"""
# Phase 2, itération 2 : « refus-net » rendait le modèle trop strict sur les dates (expositions en
# cours écartées, refus à tort sur une question datée). On lui dit ce qui est vrai : le contexte est
# déjà filtré sur la ville et la période ; il ne juge plus que l'adéquation à la demande.
_RULE_CONTEXT_FILTERED = """- Les événements du contexte ont déjà été sélectionnés pour la ville et la période \
demandées, quand la question en précise : un événement qui se déroule sur plusieurs jours, comme \
une exposition, correspond dès qu'il couvre la date demandée.
"""
_RULE_REFUSAL_NET_2 = """- Si aucun événement du contexte ne correspond à ce qui est demandé, ou si la \
question ne porte pas sur un événement culturel, réponds seulement, en une phrase, que tu n'as \
trouvé aucun événement correspondant : ne propose alors aucun autre événement ni aucune \
alternative.
"""
_PROMPT_FOOTER = "- Réponds en français, de façon concise et naturelle."

SYSTEM_PROMPTS = {
    "v1": _PROMPT_HEADER + _RULE_REFUSAL_V1 + _PROMPT_FOOTER,
    "refus-net": _PROMPT_HEADER + _RULE_REFUSAL_NET + _PROMPT_FOOTER,
    "refus-net-exhaustif": _PROMPT_HEADER + _RULE_REFUSAL_NET + _RULE_EXHAUSTIVE + _PROMPT_FOOTER,
    "refus-net-2": _PROMPT_HEADER + _RULE_CONTEXT_FILTERED + _RULE_REFUSAL_NET_2 + _PROMPT_FOOTER,
}
# Adoptée en phase 2 (D16) après deux A/B sur le jeu dev ; « v1 » reste disponible.
DEFAULT_PROMPT_VERSION = "refus-net-2"
SYSTEM_PROMPT = SYSTEM_PROMPTS[DEFAULT_PROMPT_VERSION]


def build_prompt(version: str = DEFAULT_PROMPT_VERSION) -> ChatPromptTemplate:
    """Prompt envoyé au modèle pour une version de la consigne."""
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPTS[version]),
            ("human", "Contexte :\n{context}\n\nQuestion : {question}"),
        ]
    )


# Construction du prompt envoyé au LLM (consigne par défaut)
PROMPT = build_prompt()


# Objet utilisé pour retourner à la fois la réponse et les documents sources
@dataclass
class RagAnswer:
    answer: str
    sources: list[Document]
    period: Period | None = None  # période reconnue dans la question (v2), pour la traçabilité


def get_llm(
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
) -> ChatMistralAI:
    """Initialiser le modèle Mistral."""

    return ChatMistralAI(
        model=model,
        temperature=temperature,
    )


def message_text(content: str | list) -> str:
    """Texte d'une réponse de LLM. Certains modèles (raisonnement) renvoient une liste de blocs
    (« thinking », « text ») : on ne garde que le texte destiné à l'utilisateur."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def format_docs(documents: list[Document]) -> str:
    """Mettre les documents récupérés dans un format lisible par le LLM."""

    blocks = []

    for doc in documents:
        meta = doc.metadata

        # Informations principales de l'événement
        header = (
            f"{meta.get('title_fr', 'Événement')} — "
            f"{meta.get('daterange_fr', '')} — "
            f"{meta.get('location_city', '')}"
        )

        source = meta.get("canonicalurl")

        # On ajoute le contenu du document sous l'en-tête
        block = f"{header}\n{doc.page_content}"

        # Ajout de l'URL si elle est disponible
        if source:
            block += f"\nSource : {source}"

        blocks.append(block)

    # Séparation des événements par une ligne vide
    return "\n\n".join(blocks)


def _normalize(text: str) -> str:
    """Mettre un texte en minuscules, sans accents ni apostrophes typographiques."""

    text = text.replace("’", "'").lower()
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def get_known_cities(vectorstore: VectorStore) -> list[str]:
    """Lister les villes présentes dans l'index (métadonnée location_city des chunks).

    Une même ville peut être saisie sous plusieurs graphies dans Open Agenda (« Strasbourg »
    et « STRASBOURG ») : on ne garde qu'une graphie par nom normalisé.
    """

    # Le docstore est propre à FAISS : pour un autre vector store, on ne filtre simplement pas.
    documents = getattr(getattr(vectorstore, "docstore", None), "_dict", {})
    by_key: dict[str, str] = {}
    for doc in documents.values():
        city = doc.metadata.get("location_city")
        if city:
            by_key.setdefault(_normalize(city), city)
    return sorted(by_key.values())


# « Grand Est » ne doit pas être lu comme la commune de Grand (Vosges).
REGION_PATTERN = re.compile(r"grand[\s-]+est")


def detect_city(question: str, cities: list[str]) -> str | None:
    """Retrouver la ville citée dans la question, ou None s'il n'y en a pas.

    La recherche sémantique seule ne sait pas restreindre à « Colmar » : les embeddings
    rapprochent les sens, pas les noms de lieux. On repère donc la ville par correspondance
    de mots entiers (sans tenir compte de la casse ni des accents), en essayant les noms les
    plus longs d'abord pour que « Saint-Dizier » l'emporte sur un nom plus court qu'il contient.
    Le nom de la région (« Grand Est ») est retiré de la question avant la recherche.
    """

    normalized_question = REGION_PATTERN.sub(" ", _normalize(question))
    for city in sorted(cities, key=len, reverse=True):
        pattern = r"(?<!\w)" + re.escape(_normalize(city)) + r"(?!\w)"
        if re.search(pattern, normalized_question):
            return city
    return None


def retrieve(
    vectorstore: VectorStore,
    question: str,
    k: int = DEFAULT_K,
    period: Period | None = None,
) -> list[Document]:
    """Rechercher les k événements les plus proches, restreints à la ville citée et à la période
    visée s'il y en a.

    Sans période (comportement v1) : si la ville citée n'a aucun résultat, on retombe sur une
    recherche simple. Avec une période (v2, phase 1) : si aucun événement ne tombe dans la période
    (et la ville), on ne renvoie RIEN, pour que le modèle réponde « aucun » au lieu de proposer des
    événements hors période (« Sauvage, vendredi 9 octobre » pour « ce week-end », mesuré en v1).
    """

    city = detect_city(question, get_known_cities(vectorstore))
    city_key = _normalize(city) if city else None

    def keep(meta: dict) -> bool:
        # Ville : graphies normalisées (« Strasbourg » et « STRASBOURG » désignent la même ville).
        if city_key is not None and _normalize(meta.get("location_city") or "") != city_key:
            return False
        # Période : l'événement a au moins une journée dans la période demandée.
        if period is not None and not period.overlaps(
            meta.get("firstdate_begin"), meta.get("lastdate_end")
        ):
            return False
        return True

    if city_key is not None or period is not None:
        # fetch_k = taille de l'index, car FAISS applique le filtre APRÈS avoir récupéré les
        # fetch_k plus proches voisins.
        filtered = vectorstore.similarity_search(
            question, k=k, filter=keep, fetch_k=max(vectorstore.index.ntotal, k)
        )
        if filtered or period is not None:
            return filtered

    # Pas de ville ni de période (ou aucun événement dans cette ville) : recherche simple.
    return vectorstore.similarity_search(question, k=k)


def today_in_paris() -> date:
    """Date du jour pour les utilisateurs (heure de Paris) : à 00h30 à Paris, l'UTC est encore la veille."""
    return datetime.now(ZoneInfo("Europe/Paris")).date()


def answer_question(
    vectorstore: VectorStore,
    llm: BaseChatModel,
    question: str,
    k: int = DEFAULT_K,
    today: date | None = None,
    date_in_prompt: bool = DEFAULT_DATE_IN_PROMPT,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> RagAnswer:
    """Rechercher les événements proches de la question et générer la réponse.

    `today` : date de référence pour « demain », « ce week-end »… (date du snapshot en évaluation,
    date du jour à Paris sinon). `date_in_prompt` : donner aussi au modèle la date du jour et la
    période retenue (variante mesurée en A/B, phase 1). `prompt_version` : version de la
    consigne (SYSTEM_PROMPTS, phase 2).
    """

    today = today or today_in_paris()
    period = extract_period(question, today)

    # Recherche des k événements les plus proches dans FAISS (filtrés sur la ville et la période)
    sources = retrieve(vectorstore, question, k=k, period=period)

    # Transformation des documents en contexte textuel pour le LLM
    context = format_docs(sources) if sources else NO_EVENT_CONTEXT

    if date_in_prompt:
        dates = f"Date du jour : {format_day(today)}."
        if period is not None:
            dates += f"\nPériode demandée : {period.describe()}."
        context = f"{dates}\n\n{context}"

    # Construction du prompt avec le contexte et la question
    messages = build_prompt(prompt_version).format_messages(
        context=context,
        question=question,
    )

    # Génération de la réponse avec Mistral
    response = llm.invoke(messages)

    return RagAnswer(
        answer=message_text(response.content),
        sources=sources,
        period=period,
    )
