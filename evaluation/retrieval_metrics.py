"""Deterministic retrieval metrics. No model judges anything here.

A result counts as relevant when it overlaps a page listed for the question. Listed pages are
alternatives that each answer the question, so Recall@K is the share of questions with at
least one of them in the first K results.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

CUTOFFS = (1, 3, 5, 10)
SPLITS = ("tune", "final")


@dataclass(frozen=True)
class Question:
    id: str
    kind: str
    split: str
    question: str
    reference_answer: str | None
    expected: dict[str, frozenset[int]]  # book -> PDF pages

    @property
    def answerable(self) -> bool:
        return bool(self.expected)


@dataclass(frozen=True)
class Retrieved:
    book: str
    page_start: int
    page_end: int
    score: float


def load_questions(path: Path) -> list[Question]:
    questions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["split"] not in SPLITS:
            raise ValueError(f"{row['id']}: unknown split {row['split']!r}")
        expected = {item["book"]: frozenset(item["pages"]) for item in row["expected"]}
        if bool(expected) != bool(row["reference_answer"]):
            raise ValueError(f"{row['id']}: needs both an answer and pages, or neither")
        questions.append(
            Question(
                row["id"],
                row["kind"],
                row["split"],
                row["question"],
                row["reference_answer"],
                expected,
            )
        )
    if len({question.id for question in questions}) != len(questions):
        raise ValueError("Question IDs must be unique")
    return questions


def is_relevant(question: Question, result: Retrieved) -> bool:
    pages = question.expected.get(result.book, frozenset())
    return any(result.page_start <= page <= result.page_end for page in pages)


def first_relevant_rank(question: Question, results: Sequence[Retrieved]) -> int | None:
    return next((n for n, r in enumerate(results, 1) if is_relevant(question, r)), None)


def summarise(pairs: Sequence[tuple[Question, Sequence[Retrieved]]]) -> dict[str, float]:
    """Average over answerable questions only."""
    scored = [(q, results) for q, results in pairs if q.answerable]
    if not scored:
        return {"questions": 0}
    ranks = [first_relevant_rank(q, results) for q, results in scored]
    summary: dict[str, float] = {"questions": len(scored)}
    for k in CUTOFFS:
        summary[f"recall@{k}"] = sum(r is not None and r <= k for r in ranks) / len(scored)
    for k in CUTOFFS:
        found = sum(is_relevant(q, r) for q, results in scored for r in results[:k])
        summary[f"precision@{k}"] = found / (k * len(scored))
    deepest = max(CUTOFFS)
    summary[f"mrr@{deepest}"] = sum(1 / r for r in ranks if r and r <= deepest) / len(scored)
    return summary


def separation(answerable: Sequence[float], unanswerable: Sequence[float]) -> float:
    """Chance that a random answerable question outscores a random unanswerable one."""
    pairs = [(a, b) for a in answerable for b in unanswerable]
    return sum(1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs) / len(pairs)
