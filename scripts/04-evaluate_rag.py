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

Fait de vrais appels à l'API Mistral (génération des réponses + jugement des
métriques) : coûte quelques dizaines de centimes et prend une minute ou deux, ce
n'est volontairement pas un test pytest (pas lancé à chaque `pytest`).
"""

import argparse
from pathlib import Path

from dotenv import load_dotenv

from app.rag.chain import get_llm
from app.rag.evaluation import (
    EVAL_SETS,
    build_snapshot_vectorstore,
    load_qa_dataset,
    run_evaluation,
)
from app.vectorstore.build import get_embeddings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "eval"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--jeu",
        choices=sorted(EVAL_SETS),
        default="dev",
        help="jeu d'évaluation : dev (mise au point, défaut) ou test (figé, mesure seulement)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    eval_set = EVAL_SETS[args.jeu]
    dataset_path = EVAL_DIR / eval_set.dataset_filename
    snapshot_path = EVAL_DIR / "snapshot" / eval_set.snapshot_filename
    results_path = EVAL_DIR / eval_set.results_filename

    load_dotenv(PROJECT_ROOT / ".env")

    qa_pairs = load_qa_dataset(dataset_path)
    print(f"Jeu {eval_set.name!r} : {len(qa_pairs)} questions chargées depuis {dataset_path}")

    embeddings = get_embeddings()
    print(f"Construction de l'index du snapshot ({eval_set.snapshot_date.date()})...")
    vectorstore = build_snapshot_vectorstore(snapshot_path, eval_set.snapshot_date, embeddings)
    llm = get_llm()

    print("Évaluation en cours (appels réels à Mistral)...")
    results_df = run_evaluation(qa_pairs, vectorstore, llm, embeddings)

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(results_path, index=False)
    print(f"Détail par question sauvegardé dans {results_path}")

    print("\nMoyennes par métrique :")
    numeric_columns = results_df.select_dtypes(include="number").columns
    for col in numeric_columns:
        print(f"  {col}: {results_df[col].mean():.3f}")


if __name__ == "__main__":
    main()
