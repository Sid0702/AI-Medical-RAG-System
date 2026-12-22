import json
from pathlib import Path

import pytest

from retrieval_metrics import (
    Question,
    Retrieved,
    first_relevant_rank,
    load_questions,
    separation,
    summarise,
)

DATASET = Path(__file__).parents[2] / "evaluation/datasets/library_v1.jsonl"


def question(**expected: set[int]) -> Question:
    pages = {book: frozenset(numbers) for book, numbers in expected.items()}
    return Question("q", "direct", "tune", "?", "a" if pages else None, pages)


def hit(book: str, start: int, end: int | None = None) -> Retrieved:
    return Retrieved(book, start, end or start, 0.5)


def test_rank_needs_the_right_book_and_page() -> None:
    results = [hit("B", 7), hit("A", 9), hit("A", 6, 7)]
    assert first_relevant_rank(question(A={7}), results) == 3
    assert first_relevant_rank(question(A={1}), results) is None


def test_summary_values() -> None:
    pairs = [
        (question(A={1}), [hit("A", 1), hit("A", 2), hit("A", 1)]),
        (question(A={5}, B={3}), [hit("A", 1), hit("B", 3), hit("A", 9)]),
        (question(A={8}), [hit("A", 1)]),
        (question(), [hit("A", 1)]),
    ]
    summary = summarise(pairs)
    assert summary["questions"] == 3
    assert summary["recall@1"] == pytest.approx(1 / 3)
    assert summary["recall@3"] == pytest.approx(2 / 3)
    assert summary["precision@3"] == pytest.approx(3 / 9)
    assert summary["mrr@10"] == pytest.approx((1 + 1 / 2) / 3)


def test_separation() -> None:
    assert separation([0.9, 0.8], [0.1]) == 1
    assert separation([0.5], [0.5]) == 0.5


def test_dataset_is_valid_and_both_splits_have_every_kind() -> None:
    questions = load_questions(DATASET)
    kinds = {q.kind for q in questions}
    for split in ("tune", "final"):
        assert {q.kind for q in questions if q.split == split} == kinds


def test_answer_without_pages_is_rejected(tmp_path) -> None:
    row = {"id": "x", "kind": "direct", "split": "tune", "question": "?", "expected": []}
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({**row, "reference_answer": "yes"}), encoding="utf-8")
    with pytest.raises(ValueError, match="neither"):
        load_questions(path)
