"""
Évaluer le système RAG avec Ragas sur un jeu de questions annoté.

Deux jeux (voir EVAL_SETS dans app/rag/evaluation.py) :
- `--jeu dev` (défaut, comportement de la v1) : eval/qa_dataset.json, snapshot du 24/09/2026.
  Jeu de mise au point : on a le droit de régler le système dessus.
- `--jeu test` : eval/test_v2.json, snapshot du 04/12/2026. Jeu de test figé : on ne règle
  JAMAIS dessus, on y mesure seulement.

    poetry run python scripts/04-evaluate_rag.py --jeu test

L'évaluation s'exécute toujours sur le snapshot figé des données (eval/snapshot/), pas sur
l'index de production : les événements à venir périment chaque jour, et les scores
resteraient sinon incomparables d'un jour à l'autre. L'index du snapshot est reconstruit
en mémoire à chaque exécution (une à deux minutes de vectorisation locale, sans clé API).

Phase 1 bis : `--modele` choisit le générateur, `--juge` le juge Ragas (figé par défaut, distinct
des générateurs comparés). Phase 2 : `--consigne` choisit la version de la consigne ;
`--juge aucun` saute Ragas (contrôle sans juge seulement : mise au point sur le jeu dev quasi
gratuite, Ragas réservé à la mesure sur le jeu de test). Tokens consommés et durée de génération sont archivés (coût, latence).

Fait de vrais appels à l'API Mistral (génération des réponses + jugement des
métriques) : coûte quelques dizaines de centimes et prend une minute ou deux, ce
n'est volontairement pas un test pytest (pas lancé à chaque `pytest`).
"""

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from dotenv import load_dotenv

from langchain_core.callbacks import get_usage_metadata_callback

from app.rag.chain import (
    DEFAULT_DATE_IN_PROMPT,
    DEFAULT_MODEL,
    DEFAULT_PROMPT_VERSION,
    SYSTEM_PROMPTS,
    get_llm,
)
from app.rag.evaluation import (
    DEFAULT_JUDGE_MODEL,
    EVAL_SETS,
    JUDGE_TEMPERATURE,
    build_snapshot_vectorstore,
    collect_answers,
    load_qa_dataset,
    run_evaluation,
    usage_by_model,
)
from app.rag.judge_free import check_rag_answer, generic_segments, sources_of, summarize_checks
from app.vectorstore.build import get_embeddings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "eval"
RUNS_DIR = EVAL_DIR / "runs"


def git_revision() -> str:
    """Commit évalué (+ « -modifié » si l'arbre de travail n'est pas propre)."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        # Fichiers suivis seulement, hors eval/runs/ : les archives (créées par l'exécution, ou
        # complétées par 05-recheck / 06-rejudge) sont des résultats, pas du code évalué.
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)eval/runs"],
            capture_output=True,
            text=True,
        ).stdout
        return sha + ("-modifie" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--jeu",
        choices=sorted(EVAL_SETS),
        default="dev",
        help="jeu d'évaluation : dev (mise au point, défaut) ou test (figé, mesure seulement)",
    )
    parser.add_argument(
        "--date-prompt",
        choices=["oui", "non"],
        default="oui" if DEFAULT_DATE_IN_PROMPT else "non",
        help="donner la date du jour et la période au modèle (A/B de la phase 1)",
    )
    parser.add_argument("--modele", default=DEFAULT_MODEL, help="modèle générateur (version datée)")
    parser.add_argument(
        "--juge", default=DEFAULT_JUDGE_MODEL, help="modèle juge Ragas (figé), ou « aucun »"
    )
    parser.add_argument(
        "--consigne",
        choices=sorted(SYSTEM_PROMPTS),
        default=DEFAULT_PROMPT_VERSION,
        help="version de la consigne donnée au modèle (phase 2)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    eval_set = EVAL_SETS[args.jeu]
    dataset_path = EVAL_DIR / eval_set.dataset_filename
    snapshot_path = EVAL_DIR / "snapshot" / eval_set.snapshot_filename
    results_path = EVAL_DIR / eval_set.results_filename

    revision = git_revision()  # lue AVANT l'exécution
    load_dotenv(PROJECT_ROOT / ".env")

    qa_pairs = load_qa_dataset(dataset_path)
    print(f"Jeu {eval_set.name!r} : {len(qa_pairs)} questions chargées depuis {dataset_path}")

    embeddings = get_embeddings()
    print(f"Construction de l'index du snapshot ({eval_set.snapshot_date.date()})...")
    vectorstore = build_snapshot_vectorstore(snapshot_path, eval_set.snapshot_date, embeddings)
    llm = get_llm(model=args.modele)
    with_ragas = args.juge != "aucun"
    judge_llm = get_llm(model=args.juge, temperature=JUDGE_TEMPERATURE) if with_ragas else None

    print(f"Génération des réponses ({args.modele}, appels réels à l'API)...")
    date_in_prompt = args.date_prompt == "oui"
    started = time.perf_counter()
    with get_usage_metadata_callback() as generation_usage:
        answers = collect_answers(
            qa_pairs,
            vectorstore,
            llm,
            today=eval_set.snapshot_date.date(),
            date_in_prompt=date_in_prompt,
            prompt_version=args.consigne,
        )
    generation_seconds = time.perf_counter() - started

    results_df = pd.DataFrame()
    judge_tokens: dict = {}
    if with_ragas:
        print(f"Évaluation Ragas (juge {args.juge})...")
        with get_usage_metadata_callback() as judge_usage:
            results_df = run_evaluation(
                qa_pairs, vectorstore, llm, embeddings, answers=answers, judge_llm=judge_llm
            )
        judge_tokens = usage_by_model(judge_usage.usage_metadata)
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(results_path, index=False)
        print(f"Détail par question sauvegardé dans {results_path}")
    else:
        print("Ragas sauté (--juge aucun) : contrôle sans juge seulement.")

    numeric_columns = results_df.select_dtypes(include="number").columns
    ragas_means = {col: round(float(results_df[col].mean()), 3) for col in numeric_columns}
    print("\nMoyennes Ragas :")
    for col, value in ragas_means.items():
        print(f"  {col}: {value:.3f}")

    # Contrôle sans juge : seulement si le jeu porte les événements attendus (jeu de test v2).
    has_expected = all("expected_uids" in item for item in qa_pairs)
    checks = []
    if has_expected:
        documents = getattr(getattr(vectorstore, "docstore", None), "_dict", {}).values()
        generic = generic_segments([doc.metadata.get("title_fr") or "" for doc in documents])
        checks = [
            check_rag_answer(item, res, generic) for item, res in zip(qa_pairs, answers, strict=True)
        ]
    summary_checks = summarize_checks(pd.DataFrame(checks)) if checks else None
    if summary_checks:
        print("\nContrôle sans juge :")
        for key, value in summary_checks.items():
            print(f"  {key}: {value}")

    # Archive de l'exécution, pour relire les verdicts et comparer les versions.
    run_dir = RUNS_DIR / f"{eval_set.name}_{datetime.now():%Y%m%d-%H%M%S}"
    run_dir.mkdir(parents=True)
    if with_ragas:
        results_df.to_csv(run_dir / "ragas.csv", index=False)
    with open(run_dir / "details.jsonl", "w", encoding="utf-8") as f:
        for i, (item, result) in enumerate(zip(qa_pairs, answers, strict=True)):
            record = {
                "question": item["question"],
                "category": item.get("category"),
                "period": result.period.describe() if result.period else None,
                "answer": result.answer,
                "retrieved": sources_of(result),
            }
            if checks:
                record["checks"] = checks[i]
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {
        "jeu": eval_set.name,
        "dataset": eval_set.dataset_filename,
        "snapshot": eval_set.snapshot_filename,
        "git": revision,
        "model": args.modele,
        "judge_model": args.juge,
        "reference_date": eval_set.snapshot_date.date().isoformat(),
        "date_in_prompt": date_in_prompt,
        "prompt_version": args.consigne,
        "date": datetime.now().isoformat(timespec="seconds"),
        "ragas": ragas_means,
        # Nombre de questions effectivement notées par métrique (le juge peut échouer : format, 429).
        "ragas_n_scored": {col: int(results_df[col].notna().sum()) for col in numeric_columns},
        "judge_free": summary_checks,
        # Coût et latence (phase 1 bis) : tokens par modèle, durée de génération (séquentielle).
        "generation_seconds": round(generation_seconds, 1),
        "generation_seconds_per_question": round(generation_seconds / len(qa_pairs), 2),
        "tokens": {
            "generation": usage_by_model(generation_usage.usage_metadata),
            "judge": judge_tokens,
        },
    }
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    (run_dir / "summary.json").write_text(summary_text, encoding="utf-8")
    print(f"\nExécution archivée dans {run_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
