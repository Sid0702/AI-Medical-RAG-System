"""Everything the routes need, built once at startup."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy import Engine, inspect

from medical_rag.accounts.service import AccountService
from medical_rag.conversations.service import ConversationService
from medical_rag.core.settings import Settings
from medical_rag.documents.service import DocumentService
from medical_rag.documents.worker import IngestionWorker, SubprocessIngestion
from medical_rag.generation.factory import connect_answer_service, create_model
from medical_rag.generation.ollama import LanguageModel
from medical_rag.retrieval.embeddings import Embedder, SentenceTransformerEmbedder
from medical_rag.retrieval.library import LibraryIndex
from medical_rag.retrieval.reranker import Reranker, create_reranker
from medical_rag.storage.database import create_database_engine, create_session_factory
from medical_rag.storage.files import uploads_folder


class CheckedModel(LanguageModel, Protocol):
    def is_ready(self) -> bool: ...


@dataclass(frozen=True)
class Parts:
    """The slow or external pieces, replaceable in tests."""

    embedder: Embedder
    reranker: Reranker | None
    model: CheckedModel
    ingest: Callable[[str], None]
    stop_ingest: Callable[[], None]


def real_parts(settings: Settings) -> Parts:
    ingestion = SubprocessIngestion(settings.ingestion_timeout_minutes)
    return Parts(
        SentenceTransformerEmbedder(settings.embedding_model),
        create_reranker(settings.reranker_model),
        create_model(settings),
        ingestion,
        ingestion.stop,
    )


@dataclass(frozen=True)
class Services:
    settings: Settings
    engine: Engine
    accounts: AccountService
    documents: DocumentService
    conversations: ConversationService
    model: CheckedModel
    worker: IngestionWorker
    stop_ingest: Callable[[], None]

    def close(self) -> None:
        self.worker.stop(self.stop_ingest)
        self.engine.dispose()


def start(settings: Settings, parts: Parts) -> Services:
    engine = create_database_engine(settings.database_url)
    if not inspect(engine).has_table("auth_sessions"):
        raise RuntimeError("The database is out of date. Run: alembic upgrade head")
    for leftover in uploads_folder(settings).glob("*.part"):
        leftover.unlink()
    sessions = create_session_factory(engine)
    library = LibraryIndex(settings, sessions, parts.embedder, parts.reranker)
    library.refresh()
    worker = IngestionWorker(sessions, library, parts.ingest)
    worker.resume()
    answers = connect_answer_service(settings, sessions, library, parts.model)
    return Services(
        settings,
        engine,
        AccountService(settings, sessions),
        DocumentService(settings, sessions, library, worker),
        ConversationService(sessions, answers),
        parts.model,
        worker,
        parts.stop_ingest,
    )
