"""Measure cited answers with the local model: `python evaluation/run_answers.py --split tune`.

Checks what can be checked without a judge: whether the system answered or declined as it
should, and whether a listed page was cited. Whether the wording is right needs a person, so
the report keeps every answer beside its reference. One question takes about 40 seconds.
"""

import argparse
import hashlib
import json
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from medical_rag.core.settings import get_settings
from medical_rag.generation.answering import Answer, Status
from medical_rag.generation.factory import create_answer_service
from retrieval_metrics import SPLITS, Question, load_questions

HERE = Path(__file__).parent


def outcome(question: Question, answer: Answer) -> str:
    if answer.status is Status.FAILED:
        return "failed"
    if not question.answerable:
        return "wrongly answered" if answer.status is Status.ANSWERED else "rightly declined"
    if answer.status is not Status.ANSWERED:
        return "wrongly declined"
    # Titles are the file names with spaces.
    pages = {book.replace("_", " "): listed for book, listed in question.expected.items()}
    cited = any(
        citation.page_start <= page <= citation.page_end
        for citation in answer.citations
        for page in pages.get(citation.title.replace("_", " "), ())
    )
    return "answered, listed page" if cited else "answered, other page"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=HERE / "datasets/library_v1.jsonl")
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--ids", nargs="*", help="only these questions")
    arguments = parser.parse_args()

    settings = get_settings()
    questions = [q for q in load_questions(arguments.dataset) if q.split == arguments.split]
    if arguments.ids:
        questions = [q for q in questions if q.id in arguments.ids]
    service, scope = create_answer_service(settings)

    folder = HERE / "reports"
    folder.mkdir(exist_ok=True)
    path = folder / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}_answers-{arguments.split}.json"
    results = []
    for question in questions:
        started = time.perf_counter()
        answer = service.answer(question.question, scope)
        results.append(
            {
                "id": question.id,
                "kind": question.kind,
                "question": question.question,
                "reference": question.reference_answer,
                "outcome": outcome(question, answer),
                "status": answer.status,
                "error_code": answer.error_code,
                "seconds": round(time.perf_counter() - started, 1),
                "model_calls": answer.model_calls,
                "dropped": answer.dropped,
                "statements": [[s.text, s.sources] for s in answer.statements],
                "citations": [c.reference for c in answer.citations],
            }
        )
        with_model = [r["seconds"] for r in results if r["model_calls"]]
        counts: dict[str, dict[str, int]] = {}
        for result in results:
            group = counts.setdefault(result["kind"], {})
            group[result["outcome"]] = group.get(result["outcome"], 0) + 1
        report = {
            "dataset": arguments.dataset.name,
            "dataset_sha256": hashlib.sha256(arguments.dataset.read_bytes()).hexdigest(),
            "split": arguments.split,
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model,
            "answer_passages": settings.answer_passages,
            "language_model": settings.ollama_model,
            "outcomes": counts,
            "median_seconds_with_model": statistics.median(with_model) if with_model else None,
            "results": results,
        }
        # Saved after every question, so an interrupted run keeps its results.
        path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(question.id, results[-1]["outcome"], f"{results[-1]['seconds']} s", flush=True)
    print(json.dumps(counts, indent=1))
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
