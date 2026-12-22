"""Measure search quality: `python evaluation/run_retrieval.py`.

Uses the index built by `python -m medical_rag.retrieval BOOK ...`. Reports go to
`evaluation/reports/`, which Git ignores.
"""

import argparse
import hashlib
import json
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sqlalchemy import select

from medical_rag.core.settings import get_settings
from medical_rag.retrieval.embeddings import SentenceTransformerEmbedder
from medical_rag.retrieval.hits import SearchResult
from medical_rag.retrieval.hybrid import HybridSearcher
from medical_rag.retrieval.keyword_index import KeywordIndex
from medical_rag.retrieval.reranker import create_reranker
from medical_rag.retrieval.vector_index import VectorIndex, index_folder
from medical_rag.storage.access import library_scope
from medical_rag.storage.database import create_database_engine, create_session_factory
from medical_rag.storage.models import Chunk, Document
from retrieval_metrics import (
    CUTOFFS,
    SPLITS,
    Retrieved,
    first_relevant_rank,
    load_questions,
    separation,
    summarise,
)

HERE = Path(__file__).parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=HERE / "datasets/library_v1.jsonl")
    parser.add_argument("--name", help="label used in the report file name")
    parser.add_argument("--mode", choices=["dense", "keyword", "hybrid"], default="hybrid")
    arguments = parser.parse_args()

    name = arguments.name or arguments.mode

    settings = get_settings()
    questions = load_questions(arguments.dataset)
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    sessions = create_session_factory(create_database_engine(settings.database_url))
    with sessions() as session:
        rows = session.execute(
            select(
                Chunk.id,
                Document.original_filename,
                Chunk.page_start,
                Chunk.page_end,
                Document.id.label("document_id"),
            ).join(Document)
        ).all()
        scope = library_scope(session)
    location = {row[0]: (Path(row[1]).stem, row[2], row[3]) for row in rows}
    document_of = {row.id: row.document_id for row in rows}

    folder = index_folder(settings.data_dir, settings.embedding_model)
    index = VectorIndex.load(folder, settings.embedding_model)
    if any(chunk_id not in location for chunk_id in index.chunk_ids):
        raise SystemExit("The index is older than the database. Build it again.")
    keywords = KeywordIndex.load(folder, index.chunk_ids)
    document_ids = [document_of[chunk_id] for chunk_id in index.chunk_ids]
    hybrid = HybridSearcher(
        index, keywords, embedder, document_ids, create_reranker(settings.reranker_model)
    )
    positions = np.array([n for n, d in enumerate(document_ids) if d in scope], dtype=np.int64)
    books = {location[index.chunk_ids[n]][0] for n in positions}
    if missing := {book for q in questions for book in q.expected} - books:
        raise SystemExit(f"Not in the index: {', '.join(sorted(missing))}")

    def search(query: str) -> SearchResult:
        if arguments.mode == "hybrid":
            return hybrid.search(query, max(CUTOFFS), scope)
        if arguments.mode == "keyword":
            return SearchResult(keywords.search(query, max(CUTOFFS), scope), 0.0)
        hits = index.search(query, embedder, max(CUTOFFS), positions)
        return SearchResult(hits, hits[0].score)

    embedder.embed(["warm up"])
    pairs = []
    latencies = []
    top_scores: dict[str, list[float]] = {}
    for question in questions:
        started = time.perf_counter()
        result = search(question.question)
        latencies.append((time.perf_counter() - started) * 1000)
        pairs.append((question, [Retrieved(*location[h.chunk_id], h.score) for h in result.hits]))
        kind = "answerable" if question.answerable else question.kind
        top_scores.setdefault(kind, []).append(result.best_similarity)

    summary = {
        "all": summarise(pairs),
        **{split: summarise([p for p in pairs if p[0].split == split]) for split in SPLITS},
        **{
            kind: summarise([p for p in pairs if p[0].kind == kind])
            for kind in sorted({q.kind for q in questions if q.answerable})
        },
        **{
            book: summarise([p for p in pairs if book in p[0].expected])
            for book in sorted({book for q in questions for book in q.expected})
        },
    }
    report = {
        "name": name,
        "mode": arguments.mode,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": arguments.dataset.name,
        "dataset_sha256": hashlib.sha256(arguments.dataset.read_bytes()).hexdigest(),
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model if arguments.mode == "hybrid" else "",
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "books": sorted(books),
        "chunks": len(positions),
        "summary": summary,
        "latency_ms": {
            "p50": statistics.median(latencies),
            "p95": statistics.quantiles(latencies, n=20)[-1],
        },
        "top_score": {
            kind: {"min": min(s), "median": statistics.median(s), "max": max(s)}
            for kind, s in top_scores.items()
        },
        "separation": {
            kind: separation(top_scores["answerable"], scores)
            for kind, scores in top_scores.items()
            if kind != "answerable"
        },
        "questions": [
            {
                "id": question.id,
                "question": question.question,
                "kind": question.kind,
                "split": question.split,
                "rank": first_relevant_rank(question, results),
                "results": [[r.book, r.page_start, r.page_end, round(r.score, 4)] for r in results],
            }
            for question, results in pairs
        ],
    }
    reports = HERE / "reports"
    reports.mkdir(exist_ok=True)
    path = reports / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}_{name}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"{'group':<22}{'n':>4}" + "".join(f"{'R@' + str(k):>7}" for k in CUTOFFS), end="")
    print(f"{'P@5':>7}{'MRR':>7}")
    for group, values in summary.items():
        print(f"{group:<22}{values['questions']:>4}", end="")
        print("".join(f"{values[f'recall@{k}']:>7.2f}" for k in CUTOFFS), end="")
        print(f"{values['precision@5']:>7.2f}{values['mrr@10']:>7.2f}")
    print("latency p50 {p50:.0f} ms, p95 {p95:.0f} ms".format(**report["latency_ms"]))
    for kind, values in report["top_score"].items():
        line = f"best similarity {kind:<16} {values['min']:.2f} to {values['max']:.2f}"
        if kind in report["separation"]:
            line += f", ranked below answerable {report['separation'][kind]:.0%} of the time"
        print(line)
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
