import json

import pytest

from documind.evals.compare import config_diff, metric_diff
from documind.evals.dataset_io import load_dataset
from documind.evals.judge import cited_sentences
from documind.evals.runner import contains_evidence


def test_cited_sentences_pairs_each_label_with_its_sentence():
    answer = "Invoices go out monthly [C1]. Support is by email [C2][C3]. No citation here."
    assert cited_sentences(answer) == [
        ("Invoices go out monthly .", "C1"),
        ("Support is by email .", "C2"),
        ("Support is by email .", "C3"),
    ]


def test_label_alone_after_a_sentence_belongs_to_it():
    assert cited_sentences("Invoices go out monthly. [C1]") == [("Invoices go out monthly.", "C1")]


def test_evidence_matches_exact_and_split_spans():
    span = "Snapshots are kept for 35 days."
    assert contains_evidence("Backups run nightly. Snapshots are  kept\nfor 35 days. More text.", span)
    # a chunk boundary cut the sentence: the chunk still holds most of it
    assert contains_evidence("... Backups run nightly. Snapshots are kept for 35", span)
    assert not contains_evidence("Logs are kept for 30 days.", span)


def test_metric_diff_knows_direction():
    rows = {r["metric"]: r for r in metric_diff(
        {"recall_at_5": 0.7, "answer_ms_p50": 1000.0},
        {"recall_at_5": 0.8, "answer_ms_p50": 1500.0},
    )}
    assert rows["recall_at_5"]["delta"] == 0.1
    assert rows["recall_at_5"]["better"] is True
    assert rows["answer_ms_p50"]["better"] is False


def test_config_diff_lists_only_changed_fields():
    a = {"name": "a", "retrieval": {"mode": "vector", "top_k": 5}}
    b = {"name": "b", "retrieval": {"mode": "hybrid", "top_k": 5}}
    assert config_diff(a, b) == {"retrieval.mode": ["vector", "hybrid"]}


def test_dataset_validation(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text(json.dumps({"id": "x", "question": "q", "expected_answer": "a", "document": "d.md"}) + "\n")
    with pytest.raises(ValueError, match="no evidence"):
        load_dataset(path)


def test_committed_golden_set_meets_the_spec():
    items = load_dataset()
    assert len(items) >= 50
    assert sum(not i.answerable for i in items) >= 5
    assert sum(i.source == "hand" and i.answerable for i in items) >= 20
    assert sum(i.source == "generated" for i in items) >= 30
