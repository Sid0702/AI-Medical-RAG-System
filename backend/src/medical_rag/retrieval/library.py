"""The searchable library: keeps both indexes in step with the database."""

import threading
from collections.abc import Collection

from sqlalchemy import or_, select, update
from sqlalchemy.orm import Session, sessionmaker

from medical_rag.core.settings import Settings
from medical_rag.retrieval.embeddings import Embedder, SentenceTransformerEmbedder
from medical_rag.retrieval.hits import IndexMismatchError, Scope, SearchResult
from medical_rag.retrieval.hybrid import HybridSearcher
from medical_rag.retrieval.keyword_index import KeywordIndex
from medical_rag.retrieval.reranker import Reranker, create_reranker
from medical_rag.retrieval.vector_index import VectorIndex, index_folder
from medical_rag.storage.models import Chunk, Document


class LibraryIndex:
    """Searches run while new text is embedded; they wait only while files are replaced."""

    def __init__(
        self,
        settings: Settings,
        sessions: sessionmaker[Session],
        embedder: Embedder,
        reranker: Reranker | None,
    ) -> None:
        self._folder = index_folder(settings.data_dir, embedder.model_name)
        self._sessions = sessions
        self._embedder = embedder
        self._reranker = reranker
        self._vectors: VectorIndex | None = None
        self._searcher: HybridSearcher | None = None
        self._refreshing = threading.Lock()
        self._files = threading.Lock()

    def refresh(self, add: Collection[str] = ()) -> int:
        """Make exactly the indexed documents, plus `add`, searchable. Return the chunk count.

        Also repairs indexes left behind by a crash, because the database decides.
        """
        with self._refreshing:
            with self._sessions() as session:
                rows = session.execute(
                    select(Chunk.id, Chunk.content, Chunk.document_id)
                    .join(Document)
                    .where(
                        or_(Document.status == "indexed", Document.id.in_(add)),
                        Document.deleted_at.is_(None),
                        Chunk.version == Document.version,
                    )
                    .order_by(Document.original_filename, Document.id, Chunk.chunk_index)
                ).all()
            chunk_ids = [row.id for row in rows]
            document_ids = [row.document_id for row in rows]
            if not self._is_current(chunk_ids, document_ids):
                self._replace(chunk_ids, [row.content for row in rows], document_ids)
            if add:
                with self._sessions() as session:
                    session.execute(
                        update(Document).where(Document.id.in_(add)).values(status="indexed")
                    )
                    session.commit()
            return len(chunk_ids)

    def search(self, query: str, limit: int, scope: Scope) -> SearchResult:
        with self._files:
            if self._searcher is None:
                return SearchResult([], 0.0, is_weak=True)
            return self._searcher.search(query, limit, scope)

    def _is_current(self, chunk_ids: list[str], document_ids: list[str]) -> bool:
        if self._vectors is None:
            try:
                self._vectors = VectorIndex.load(self._folder, self._embedder.model_name)
            except IndexMismatchError:
                return not chunk_ids
        if self._vectors.chunk_ids != chunk_ids:
            return False
        if self._searcher is None:
            try:
                self._open(KeywordIndex.load(self._folder, chunk_ids), document_ids)
            except IndexMismatchError:
                return False
        return True

    def _replace(self, chunk_ids: list[str], texts: list[str], document_ids: list[str]) -> None:
        if not chunk_ids:
            with self._files:
                self._vectors = self._searcher = None
                VectorIndex.remove(self._folder)
                KeywordIndex.build(self._folder, [], [], [])
            return
        if self._vectors is None:
            vectors = VectorIndex.build(chunk_ids, texts, self._embedder)
        else:
            vectors = self._vectors.updated(chunk_ids, texts, self._embedder)
        with self._files:
            vectors.save(self._folder)
            self._vectors = vectors
            keywords = KeywordIndex.build(self._folder, chunk_ids, texts, document_ids)
            self._open(keywords, document_ids)

    def _open(self, keywords: KeywordIndex, document_ids: list[str]) -> None:
        assert self._vectors is not None
        self._searcher = HybridSearcher(
            self._vectors, keywords, self._embedder, document_ids, self._reranker
        )


def create_library(settings: Settings, sessions: sessionmaker[Session]) -> LibraryIndex:
    return LibraryIndex(
        settings,
        sessions,
        SentenceTransformerEmbedder(settings.embedding_model),
        create_reranker(settings.reranker_model),
    )
