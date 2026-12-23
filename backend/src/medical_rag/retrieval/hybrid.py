"""Combine meaning-based and keyword search."""

from collections.abc import Sequence

import numpy as np

from medical_rag.retrieval.embeddings import Embedder
from medical_rag.retrieval.hits import Scope, SearchHit, SearchResult
from medical_rag.retrieval.keyword_index import KeywordIndex
from medical_rag.retrieval.reranker import Reranker
from medical_rag.retrieval.vector_index import Positions, VectorIndex

# Chosen on the tuning questions. The usual constant of 60 lets a chunk that is mediocre in both
# lists beat one that is first in a single list, which buried exact matches of rare terms.
RRF_CONSTANT = 5
CANDIDATES = 20  # taken from each index before combining
RERANKED = 20  # combined results the reranker reads, about one second on a laptop CPU
# Below this, and with no chunk holding every topic word, the library is treated as silent.
# Low on purpose: a wrong refusal is worse than asking the model, which can still refuse.
WEAK_SIMILARITY = 0.45


def fuse(rankings: Sequence[Sequence[SearchHit]], limit: int) -> list[SearchHit]:
    """Reciprocal Rank Fusion: only positions count, so the two score scales never mix."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1 / (RRF_CONSTANT + rank)
    ordered = sorted(scores.items(), key=lambda item: -item[1])  # stable for equal scores
    return [SearchHit(chunk_id, score) for chunk_id, score in ordered[:limit]]


class HybridSearcher:
    def __init__(
        self,
        vectors: VectorIndex,
        keywords: KeywordIndex,
        embedder: Embedder,
        document_ids: Sequence[str],  # of each chunk in `vectors`, in the same order
        reranker: Reranker | None = None,
    ) -> None:
        self._vectors = vectors
        self._keywords = keywords
        self._embedder = embedder
        self._reranker = reranker
        if len(document_ids) != len(vectors.chunk_ids):
            raise ValueError("Every chunk needs its document")
        positions: dict[str, list[int]] = {}
        for position, document_id in enumerate(document_ids):
            positions.setdefault(document_id, []).append(position)
        self._positions = {d: np.array(p, dtype=np.int64) for d, p in positions.items()}

    def _allowed(self, scope: Scope) -> Positions:
        parts = [p for document_id, p in self._positions.items() if document_id in scope]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)

    def search(self, query: str, limit: int, scope: Scope) -> SearchResult:
        allowed = self._allowed(scope)
        by_meaning = self._vectors.search(query, self._embedder, CANDIDATES, allowed)
        by_keyword = self._keywords.search(query, CANDIDATES, scope)
        best = by_meaning[0].score if by_meaning else 0.0
        weak = best < WEAK_SIMILARITY and not self._keywords.has_all_words(query, scope)
        unknown = self._keywords.unknown_words(query, scope)
        if self._reranker is None or weak or unknown:  # those questions are declined anyway
            return SearchResult(fuse([by_meaning, by_keyword], limit), best, weak, unknown)
        combined = fuse([by_meaning, by_keyword], max(RERANKED, limit))
        return SearchResult(
            self._rerank(self._reranker, query, combined, limit), best, weak, unknown
        )

    def _rerank(
        self, reranker: Reranker, query: str, combined: list[SearchHit], limit: int
    ) -> list[SearchHit]:
        """Blend both orders: alone, the reranker dropped some pages that search had right."""
        if not combined:
            return []
        texts = self._keywords.texts([hit.chunk_id for hit in combined])
        scores = reranker.score(query, texts)
        reranked = [SearchHit(h.chunk_id, s) for h, s in zip(combined, scores, strict=True)]
        reranked.sort(key=lambda hit: -hit.score)
        return fuse([combined, reranked], limit)
