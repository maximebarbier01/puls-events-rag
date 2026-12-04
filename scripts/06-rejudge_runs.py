"""
Rejuger avec Ragas des exécutions archivées (eval/runs/<jeu>_<date>/), SANS régénérer les réponses.

Pourquoi (phase 1 bis, décision D14) : jusqu'ici le générateur (mistral-small) se notait lui-même.
Pour comparer des générateurs, toutes les réponses doivent être notées par le MÊME juge, distinct
d'eux. ragas.csv archive la question, les contextes récupérés, la réponse et la référence : on
renote exactement ce que le système avait produit.

Rien n'est écrasé : les notes du juge sont écrites dans `ragas_juge-<modèle>.csv` et ajoutées à
summary.json sous `rejudged.<modèle>` ; `ragas` (notes d'origine) reste inchangé.

    poetry run python scripts/06-rejudge_runs.py eval/runs/dev_20261204-142505 [...] [--juge mistral-large-2512]
"""

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback

from app.rag.chain import get_llm
from app.rag.evaluation import (
    DEFAULT_JUDGE_MODEL,
    JUDGE_TEMPERATURE,
    dataset_from_ragas_csv,
    judge_dataset,
    usage_by_model,
)
from app.vectorstore.build import get_embeddings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRIC_COLUMNS = [
    "faithfulness",
    "answer_relevancy",
    "llm_context_precision_with_reference",
    "context_recall",
]


def git_revision() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def rejudge(run_dir: Path, judge_model: str, embeddings, revision: str) -> dict:
    archived = pd.read_csv(run_dir / "ragas.csv")
    judge_llm = get_llm(model=judge_model, temperature=JUDGE_TEMPERATURE)
    with get_usage_metadata_callback() as usage:
        scores = judge_dataset(dataset_from_ragas_csv(archived), judge_llm, embeddings)
    if scores["user_input"].tolist() != archived["user_input"].tolist():
        raise ValueError(f"{run_dir} : l'ordre des questions a changé pendant le jugement")
    scores.to_csv(run_dir / f"ragas_juge-{judge_model}.csv", index=False)

    metrics = [col for col in METRIC_COLUMNS if col in scores.columns]
    result = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "git": revision,
        "ragas": {col: round(float(scores[col].mean()), 3) for col in metrics},
        "ragas_n_scored": {col: int(scores[col].notna().sum()) for col in metrics},
        "tokens": usage_by_model(usage.usage_metadata),
    }
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.setdefault("rejudged", {})[judge_model] = result
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", type=Path, help="dossiers eval/runs/<jeu>_<date>")
    parser.add_argument("--juge", default=DEFAULT_JUDGE_MODEL, help="modèle juge Ragas")
    args = parser.parse_args()
    load_dotenv(PROJECT_ROOT / ".env")
    revision = git_revision()
    embeddings = get_embeddings()
    for run_dir in args.runs:
        print(run_dir.name, rejudge(run_dir, args.juge, embeddings, revision))


if __name__ == "__main__":
    main()
