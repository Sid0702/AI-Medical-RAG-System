"""Ask questions and keep the exchange.

Each question is answered on its own; earlier messages are not given to the model.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from medical_rag.core.errors import not_found
from medical_rag.generation.answering import Answer, AnswerService, Stage
from medical_rag.retrieval.passages import Passage
from medical_rag.storage.access import readable_by, search_scope
from medical_rag.storage.models import Chunk, Conversation, Document, Message, utc_now

logger = logging.getLogger(__name__)

_TITLE_LENGTH = 80


@dataclass(frozen=True)
class SavedMessage:
    message: Message
    passages: dict[str, str]  # chunk ID to text, for sources that still exist


def _reference(passage: Passage) -> dict[str, Any]:
    return {
        "chunk_id": passage.chunk_id,
        "document_id": passage.document_id,
        "title": passage.title,
        "page_start": passage.page_start,
        "page_end": passage.page_end,
        "page_label_start": passage.page_label_start,
        "page_label_end": passage.page_label_end,
    }


def _record(answer: Answer) -> dict[str, Any]:
    return {
        "statements": [{"text": s.text, "sources": s.sources} for s in answer.statements],
        "citations": [_reference(passage) for passage in answer.citations],
        "error_code": answer.error_code,
    }


class ConversationService:
    def __init__(self, sessions: sessionmaker[Session], answers: AnswerService) -> None:
        self._sessions = sessions
        self._answers = answers

    def check(self, user_id: str, conversation_id: str) -> None:
        with self._sessions() as session:
            _find(session, user_id, conversation_id)

    def ask(
        self,
        user_id: str,
        question: str,
        conversation_id: str | None,
        on_stage: Callable[[Stage], None] = lambda stage: None,
    ) -> tuple[str, SavedMessage]:
        with self._sessions() as session:
            if conversation_id is None:
                conversation = Conversation(user_id=user_id, title=_title(question))
                session.add(conversation)
                session.flush()
            else:
                conversation = _find(session, user_id, conversation_id)
            conversation.updated_at = utc_now()
            session.add(Message(conversation_id=conversation.id, role="user", content=question))
            session.commit()
            conversation_id = conversation.id
            scope = search_scope(session, user_id)

        started = time.perf_counter()
        answer = self._answers.answer(question, scope, on_stage)
        logger.info(
            "Question answered",
            extra={
                "outcome": answer.status.value,
                "error_code": answer.error_code,
                "model_calls": answer.model_calls,
                "dropped": answer.dropped,
                "duration_ms": round((time.perf_counter() - started) * 1000),
            },
        )
        message = Message(
            conversation_id=conversation_id,
            role="assistant",
            content=answer.message or "\n".join(s.text for s in answer.statements),
            status=answer.status.value,
            answer=_record(answer),
        )
        with self._sessions() as session:
            # The conversation may have been deleted while the model was writing.
            if session.get(Conversation, conversation_id) is None:
                raise not_found("Conversation")
            session.add(message)
            session.commit()
        return conversation_id, SavedMessage(
            message, {passage.chunk_id: passage.content for passage in answer.citations}
        )

    def recent(self, user_id: str) -> list[Conversation]:
        with self._sessions() as session:
            return list(
                session.scalars(
                    select(Conversation)
                    .where(Conversation.user_id == user_id)
                    .order_by(Conversation.updated_at.desc())
                )
            )

    def get(self, user_id: str, conversation_id: str) -> tuple[Conversation, list[SavedMessage]]:
        with self._sessions() as session:
            conversation = _find(session, user_id, conversation_id)
            messages = session.scalars(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.created_at)
            ).all()
            cited = {
                citation["chunk_id"]
                for message in messages
                for citation in (message.answer or {}).get("citations", [])
            }
            passages = {
                chunk_id: content
                for chunk_id, content in session.execute(
                    select(Chunk.id, Chunk.content)
                    .join(Document)
                    .where(Chunk.id.in_(cited), Document.deleted_at.is_(None), readable_by(user_id))
                )
            }
            return conversation, [SavedMessage(message, passages) for message in messages]

    def delete(self, user_id: str, conversation_id: str) -> None:
        with self._sessions() as session:
            session.delete(_find(session, user_id, conversation_id))  # its messages go with it
            session.commit()


def _find(session: Session, user_id: str, conversation_id: str) -> Conversation:
    conversation = session.scalar(
        select(Conversation).where(
            Conversation.id == conversation_id, Conversation.user_id == user_id
        )
    )
    if conversation is None:
        raise not_found("Conversation")
    return conversation


def _title(question: str) -> str:
    line = " ".join(question.split())
    return line if len(line) <= _TITLE_LENGTH else line[: _TITLE_LENGTH - 1].rstrip() + "…"
