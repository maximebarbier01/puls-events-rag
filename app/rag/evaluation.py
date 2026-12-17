"""
Évaluation automatisée du système RAG avec Ragas.

Ragas a besoin d'un LLM "juge" pour noter les réponses (fidélité, pertinence...).
Par défaut il suppose OpenAI ; on lui fournit notre propre modèle Mistral et nos
propres embeddings HuggingFace via les wrappers LangChain de Ragas, pour rester
cohérent avec le reste du projet (pas de dépendance à un second fournisseur).
"""

from __future__ import annotations

import ast
import json
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    AnswerRelevancy,
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)

from app.data.preprocessing import preprocess
from app.rag.chain import (
    DEFAULT_DATE_IN_PROMPT,
    DEFAULT_PROMPT_VERSION,
    RagAnswer,
    answer_question,
)
from app.vectorstore.build import build_index, chunk_documents, to_documents

# Snapshot figé des données Open Agenda (Grand Est, événements à venir à cette date) sur
# lequel l'évaluation s'exécute TOUJOURS : les événements à venir périment chaque jour,
# alors que les réponses de référence de eval/qa_dataset.json portent sur des événements
# précis. Sans snapshot, les scores dériveraient de jour en jour sans que le système change.
SNAPSHOT_FILENAME = "openagenda_grand-est_2026-09-24.parquet"
SNAPSHOT_DATE = datetime(2026, 9, 24, tzinfo=timezone.utc)


RAGAS_MAX_WORKERS = 2
# Juge Ragas FIGÉ, distinct de tous les modèles générateurs comparés (décision D14, phase 1 bis ;
# GLM-5.3 et Large 4 écartés : modèles à raisonnement, trop lents et trop chers pour un juge ;
# Large 3 « mistral-large-2512 » ne raisonne pas et n'est pas candidat) :
# en v1 et en phase 1, le générateur se notait lui-même. Température 0 : le juge doit être stable.
DEFAULT_JUDGE_MODEL = "mistral-large-2512"
JUDGE_TEMPERATURE = 0.0


@dataclass(frozen=True)
class EvalSet:
    """Un jeu d'évaluation = un jeu de questions + LE snapshot figé sur lequel ses
    références ont été calculées. Les deux vont ensemble : les mélanger fausserait la mesure."""

    name: str
    dataset_filename: str
    snapshot_filename: str
    snapshot_date: datetime
    results_filename: str


# v2 : deux jeux séparés (décisions D3 et D6 du journal de projet).
# - "dev" : les 14 questions de la v1, qui ont servi à régler k, le filtre ville et le prompt.
#   Jeu de MISE AU POINT : on a le droit de régler dessus.
# - "test" : jeu figé sur un snapshot distinct (04/12/2026), jamais utilisé pour régler.
#   Snapshot distinct (seuls des événements de longue durée sont communs aux deux).
EVAL_SETS: dict[str, EvalSet] = {
    "dev": EvalSet(
        name="dev",
        dataset_filename="qa_dataset.json",
        snapshot_filename=SNAPSHOT_FILENAME,
        snapshot_date=SNAPSHOT_DATE,
        results_filename="results.csv",
    ),
    "test": EvalSet(
        name="test",
        dataset_filename="test_v2.json",
        snapshot_filename="openagenda_grand-est_2026-12-04.parquet",
        snapshot_date=datetime(2026, 12, 4, tzinfo=timezone.utc),
        results_filename="results_test.csv",
    ),
}


def load_qa_dataset(path: Path) -> list[dict]:
    """Charger le jeu de questions/réponses de référence (eval/qa_dataset.json)."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_snapshot_vectorstore(
    snapshot_path: Path, snapshot_date: datetime, embeddings: Embeddings
) -> VectorStore:
    """Reconstruire, en mémoire, l'index FAISS du snapshot : nettoyage avec la date de
    référence figée (pas la date du jour), chunking, vectorisation. Le pipeline est celui de
    production (mêmes fonctions), seule la date de référence est figée."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        df = preprocess(
            snapshot_path, Path(tmp_dir) / "events_clean.parquet", reference_date=snapshot_date
        )
    chunks = chunk_documents(to_documents(df))
    return build_index(chunks, embeddings)


def collect_answers(
    qa_pairs: list[dict],
    vectorstore: VectorStore,
    llm: BaseChatModel,
    today: date | None = None,
    date_in_prompt: bool = DEFAULT_DATE_IN_PROMPT,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> list[RagAnswer]:
    """Rejouer chaque question sur le VRAI pipeline RAG (pas de raccourci). Les réponses
    servent à la fois à Ragas et au contrôle sans juge : une seule génération par question.

    `today` : date de référence des questions (« demain »…) = date du snapshot du jeu évalué."""
    return [
        answer_question(
            vectorstore,
            llm,
            pair["question"],
            today=today,
            date_in_prompt=date_in_prompt,
            prompt_version=prompt_version,
        )
        for pair in qa_pairs
    ]


def build_ragas_dataset(
    qa_pairs: list[dict],
    vectorstore: VectorStore,
    llm: BaseChatModel,
    answers: list[RagAnswer] | None = None,
) -> EvaluationDataset:
    """Construire le dataset Ragas à partir des réponses du pipeline (générées ici si
    elles ne sont pas fournies)."""
    if answers is None:
        answers = collect_answers(qa_pairs, vectorstore, llm)

    samples = [
        SingleTurnSample(
            user_input=pair["question"],
            response=result.answer,
            retrieved_contexts=[doc.page_content for doc in result.sources],
            reference=pair["reference_answer"],
        )
        for pair, result in zip(qa_pairs, answers, strict=True)
    ]
    return EvaluationDataset(samples=samples)


def get_ragas_metrics() -> list:
    """Les 4 métriques demandées par le sujet : pertinence, fidélité au contexte,
    et couverture documentaire (precision + recall du contexte récupéré)."""
    return [
        Faithfulness(),
        AnswerRelevancy(),
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
    ]


def run_evaluation(
    qa_pairs: list[dict],
    vectorstore: VectorStore,
    llm: BaseChatModel,
    embeddings: Embeddings,
    answers: list[RagAnswer] | None = None,
    judge_llm: BaseChatModel | None = None,
) -> pd.DataFrame:
    """Construire le dataset Ragas et lancer l'évaluation. Retourne un DataFrame
    avec une ligne par question et une colonne par métrique.

    `judge_llm` : juge Ragas ; à défaut, le générateur se juge lui-même (comportement v1)."""
    dataset = build_ragas_dataset(qa_pairs, vectorstore, llm, answers=answers)
    return judge_dataset(dataset, judge_llm or llm, embeddings)


def judge_dataset(
    dataset: EvaluationDataset, judge_llm: BaseChatModel, embeddings: Embeddings
) -> pd.DataFrame:
    """Noter un dataset Ragas avec le juge donné (les 4 métriques du projet)."""
    result = evaluate(
        dataset=dataset,
        metrics=get_ragas_metrics(),
        llm=LangchainLLMWrapper(judge_llm),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
        # Concurrence réduite : le tier Mistral renvoie des 429 au-delà (mesures du 04/12/2026).
        run_config=RunConfig(max_workers=RAGAS_MAX_WORKERS),
    )
    return result.to_pandas()


def dataset_from_ragas_csv(df: pd.DataFrame) -> EvaluationDataset:
    """Reconstruire le dataset Ragas d'une exécution archivée (ragas.csv) : question, contextes
    récupérés, réponse, référence. Sert à REJUGER des réponses sans les régénérer."""
    samples = [
        SingleTurnSample(
            user_input=row["user_input"],
            response=row["response"],
            retrieved_contexts=ast.literal_eval(row["retrieved_contexts"]),
            reference=row["reference"],
        )
        for _, row in df.iterrows()
    ]
    return EvaluationDataset(samples=samples)


def usage_by_model(usage: dict) -> dict:
    """Tokens consommés par modèle (callback LangChain `get_usage_metadata_callback`), en int."""
    return {
        model: {k: int(meta.get(k, 0)) for k in ("input_tokens", "output_tokens", "total_tokens")}
        for model, meta in usage.items()
    }
