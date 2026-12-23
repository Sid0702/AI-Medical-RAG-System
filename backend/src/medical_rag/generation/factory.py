"""Build the answer service from settings."""

from collections.abc import Sequence

from sqlalchemy.orm import Session, sessionmaker

from medical_rag.core.settings import Settings
from medical_rag.generation.answering import AnswerService, Searcher
from medical_rag.generation.ollama import LanguageModel, OllamaModel
from medical_rag.retrieval.hits import Scope, SearchHit
from medical_rag.retrieval.library import create_library
from medical_rag.retrieval.passages import Passage, load_passages
from medical_rag.storage.access import library_scope
from medical_rag.storage.database import create_database_engine, create_session_factory


def connect_answer_service(
    settings: Settings, sessions: sessionmaker[Session], searcher: Searcher, model: LanguageModel
) -> AnswerService:
    def passages_for(hits: Sequence[SearchHit], scope: Scope) -> list[Passage]:
        with sessions() as session:
            return load_passages(session, hits, scope)

    return AnswerService(searcher, passages_for, model, settings.answer_passages)


def create_model(settings: Settings) -> OllamaModel:
    return OllamaModel(
        settings.ollama_base_url, settings.ollama_model, settings.ollama_timeout_seconds
    )


def create_answer_service(settings: Settings) -> tuple[AnswerService, Scope]:
    """Answer from the library books outside the API, such as in evaluation."""
    sessions = create_session_factory(create_database_engine(settings.database_url))
    library = create_library(settings, sessions)
    library.refresh()
    with sessions() as session:
        scope = library_scope(session)
    return connect_answer_service(settings, sessions, library, create_model(settings)), scope
