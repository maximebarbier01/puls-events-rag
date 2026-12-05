"""
Recalculer le contrôle sans juge d'exécutions archivées (eval/runs/<jeu>_<date>/), SANS appel API.

Les réponses du système et les chunks récupérés sont archivés dans details.jsonl : quand
l'instrument de mesure est corrigé (app/rag/judge_free.py, JUDGE_FREE_VERSION), on recalcule les
verdicts sur les mêmes réponses au lieu de relancer le système. Les réponses ne sont jamais
modifiées ; seuls les champs `checks` de details.jsonl et `judge_free` de summary.json le sont.

    poetry run python scripts/05-recheck_runs.py eval/runs/test_20261204-104819 [...]
"""

import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd

from app.data.preprocessing import preprocess
from app.rag.evaluation import EVAL_SETS, load_qa_dataset
from app.rag.judge_free import check_answer, generic_segments, summarize_checks

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "eval"


def corpus_titles(snapshot_filename: str, snapshot_date) -> list[str]:
    """Titres du corpus indexé (même nettoyage que l'index du snapshot)."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        df = preprocess(
            EVAL_DIR / "snapshot" / snapshot_filename,
            Path(tmp_dir) / "events.parquet",
            reference_date=snapshot_date,
        )
    return df["title_fr"].fillna("").tolist()


def recheck(run_dir: Path) -> dict:
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    eval_set = EVAL_SETS[summary["jeu"]]
    qa_pairs = load_qa_dataset(EVAL_DIR / eval_set.dataset_filename)
    records = [json.loads(line) for line in (run_dir / "details.jsonl").open(encoding="utf-8")]
    if [r["question"] for r in records] != [q["question"] for q in qa_pairs]:
        raise ValueError(f"{run_dir} : les questions archivées ne sont pas celles du jeu actuel")

    generic = generic_segments(corpus_titles(eval_set.snapshot_filename, eval_set.snapshot_date))
    checks = [
        check_answer(item, record["answer"], record["retrieved"], generic)
        for item, record in zip(qa_pairs, records, strict=True)
    ]
    with open(run_dir / "details.jsonl", "w", encoding="utf-8") as f:
        for record, check in zip(records, checks, strict=True):
            f.write(json.dumps(record | {"checks": check}, ensure_ascii=False) + "\n")

    if (run_dir / "ragas.csv").exists():  # absent si l'exécution a sauté Ragas (--juge aucun)
        ragas = pd.read_csv(run_dir / "ragas.csv").select_dtypes(include="number")
        summary["ragas_n_scored"] = {col: int(ragas[col].notna().sum()) for col in ragas.columns}
    summary["judge_free"] = summarize_checks(pd.DataFrame(checks))
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary["judge_free"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", type=Path, help="dossiers eval/runs/<jeu>_<date>")
    for run_dir in parser.parse_args().runs:
        print(run_dir.name, recheck(run_dir))


if __name__ == "__main__":
    main()
