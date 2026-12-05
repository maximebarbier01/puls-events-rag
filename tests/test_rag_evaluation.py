"""Tests de app.rag.evaluation — faux embeddings, aucun appel réseau ni modèle réel."""
import json
from datetime import datetime, timezone

import pandas as pd

from pathlib import Path

from app.rag.chain import DEFAULT_MODEL
from app.rag.evaluation import (
    DEFAULT_JUDGE_MODEL,
    EVAL_SETS,
    SNAPSHOT_DATE as DEV_SNAPSHOT_DATE,
    SNAPSHOT_FILENAME,
    build_snapshot_vectorstore,
    dataset_from_ragas_csv,
    load_qa_dataset,
    usage_by_model,
)

SNAPSHOT_DATE = datetime(2026, 9, 24, tzinfo=timezone.utc)


def _status(status_id: int) -> str:
    return json.dumps({"id": status_id, "label": {"fr": "x"}})


def _event(uid: str, title: str, end: str, source: str = "Centre Pompidou-Metz") -> dict:
    return {
        "uid": uid,
        "title_fr": title,
        "description_fr": "desc",
        "longdescription_fr": None,
        "conditions_fr": None,
        "keywords_fr": None,
        "accessibility_label_fr": None,
        "daterange_fr": "1er octobre",
        "firstdate_begin": "2026-10-01T18:00:00+00:00",
        "lastdate_end": end,
        "location_name": "Salle",
        "location_city": "Metz",
        "location_lat": 49.1,
        "location_lon": 6.2,
        "canonicalurl": f"https://openagenda.com/x/events/{uid}",
        "originagenda_title": source,
        "status": _status(1),
    }


def test_snapshot_vectorstore_uses_the_frozen_reference_date_not_today(tmp_path, fake_embeddings):
    # "avant" est terminé à la date du snapshot, "apres" est à venir : le résultat ne doit
    # dépendre que de SNAPSHOT_DATE, pas de la date à laquelle on lance le test.
    df = pd.DataFrame(
        [
            _event("avant", "Concert passé", "2026-09-20T20:00:00+00:00"),
            _event("apres", "Concert à venir", "2026-10-01T20:00:00+00:00"),
            _event("emploi", "Salon emploi", "2026-10-02T20:00:00+00:00", source="Mes événements France Travail"),
        ]
    )
    snapshot = tmp_path / "snapshot.parquet"
    df.to_parquet(snapshot)

    vectorstore = build_snapshot_vectorstore(snapshot, SNAPSHOT_DATE, fake_embeddings)

    uids = {doc.metadata["uid"] for doc in vectorstore.similarity_search("concert", k=10)}
    assert uids == {"apres"}


def test_load_qa_dataset_reads_question_and_reference(tmp_path):
    path = tmp_path / "qa.json"
    path.write_text(json.dumps([{"question": "Q ?", "reference_answer": "R"}]), encoding="utf-8")

    assert load_qa_dataset(path) == [{"question": "Q ?", "reference_answer": "R"}]


EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"


def test_dev_eval_set_keeps_v1_behaviour():
    # --jeu dev (défaut) doit rejouer exactement l'évaluation de la v1.
    dev = EVAL_SETS["dev"]
    assert dev.dataset_filename == "qa_dataset.json"
    assert dev.snapshot_filename == SNAPSHOT_FILENAME
    assert dev.snapshot_date == DEV_SNAPSHOT_DATE == SNAPSHOT_DATE
    assert dev.results_filename == "results.csv"


def test_eval_sets_are_separated():
    # Jeu de mise au point et jeu de test : ni snapshot, ni questions, ni résultats en commun.
    dev, test = EVAL_SETS["dev"], EVAL_SETS["test"]
    assert dev.snapshot_filename != test.snapshot_filename
    assert dev.dataset_filename != test.dataset_filename
    assert dev.results_filename != test.results_filename
    assert test.snapshot_date > dev.snapshot_date


def test_eval_set_snapshots_exist():
    for eval_set in EVAL_SETS.values():
        assert (EVAL_DIR / "snapshot" / eval_set.snapshot_filename).is_file()


def test_test_set_is_frozen():
    # Le jeu de test v2 est figé (décision D3) : toute modification de eval/test_v2.json,
    # même involontaire, doit faire échouer la CI. Ne jamais mettre à jour l'empreinte pour
    # « corriger » un score ; une correction de référence se documente dans le journal.
    import hashlib

    test = EVAL_SETS["test"]
    dataset_path = EVAL_DIR / test.dataset_filename
    expected = (EVAL_DIR / "test_v2.sha256").read_text(encoding="utf-8").strip()
    assert hashlib.sha256(dataset_path.read_bytes()).hexdigest() == expected


def test_test_set_is_well_formed():
    test = EVAL_SETS["test"]
    dataset = load_qa_dataset(EVAL_DIR / test.dataset_filename)
    assert len(dataset) == 30
    for item in dataset:
        assert item["n_expected_events"] == len(item["expected_uids"])
        assert item["reference_date"] == test.snapshot_date.date().isoformat()
        if item["category"] in {"refus_perimetre", "hors_perimetre"}:
            assert item["n_expected_events"] == 0
        else:
            assert 1 <= item["n_expected_events"] <= 5


def test_dataset_from_archived_ragas_csv_keeps_contexts(tmp_path):
    # Rejugement (phase 1 bis) : on relit ragas.csv tel que Ragas l'écrit, contextes compris.
    archived = pd.DataFrame(
        {
            "user_input": ["Quels concerts à Wassy ?"],
            "retrieved_contexts": [["Concert A\nLieu : Wassy", "Concert B, l'été"]],
            "response": ["Concert A."],
            "reference": ["Concert A et Concert B."],
            "faithfulness": [1.0],
        }
    )
    archived.to_csv(tmp_path / "ragas.csv", index=False)
    dataset = dataset_from_ragas_csv(pd.read_csv(tmp_path / "ragas.csv"))
    sample = dataset.samples[0]
    assert sample.retrieved_contexts == ["Concert A\nLieu : Wassy", "Concert B, l'été"]
    assert sample.response == "Concert A."


def test_judge_is_pinned_and_distinct_from_the_generator():
    assert DEFAULT_JUDGE_MODEL != DEFAULT_MODEL
    assert "latest" not in DEFAULT_MODEL and "latest" not in DEFAULT_JUDGE_MODEL


def test_usage_by_model_converts_to_plain_ints():
    usage = {"m": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "extra": 1}}
    assert usage_by_model(usage) == {"m": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}}
