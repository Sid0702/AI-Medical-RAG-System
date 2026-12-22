"""SQLAlchemy models.

`library` documents belong to nobody and every signed-in user can read them. `private`
documents belong to their owner. Rows from before accounts existed have no owner, so nobody
sees them until the first administrator takes them over.
"""

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    CheckConstraint,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def new_id() -> str:
    return str(uuid.uuid4())


def utc_now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    __table_args__ = (CheckConstraint("role IN ('user', 'admin')", name="ck_users_role"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    email: Mapped[str] = mapped_column(unique=True)  # lower case
    password_hash: Mapped[str]
    display_name: Mapped[str]
    role: Mapped[str] = mapped_column(default="user")
    is_active: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(default=utc_now, onupdate=utc_now)
    last_login_at: Mapped[datetime | None]


class AuthSession(Base):
    """One sign-in. Tokens name it, so signing out ends them at once."""

    __tablename__ = "auth_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(default=utc_now)
    expires_at: Mapped[datetime]
    revoked_at: Mapped[datetime | None]


class AuditEvent(Base):
    """Who did what to which record. Never holds document text, questions or passwords."""

    __tablename__ = "audit_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    actor_user_id: Mapped[str | None] = mapped_column(ForeignKey("users.id"))
    action: Mapped[str]
    resource_type: Mapped[str]
    resource_id: Mapped[str | None]
    outcome: Mapped[str]
    request_id: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(default=utc_now, index=True)


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("visibility IN ('private', 'library')", name="ck_documents_visibility"),
        CheckConstraint(
            "status IN ('queued', 'processing', 'processed', 'indexed', 'failed')",
            name="ck_documents_status",
        ),
        # The same file may exist once in the library and once per owner. One owner must not
        # learn from an upload that another has it.
        Index("uq_documents_owner_sha256", "owner_id", "sha256", unique=True),
        Index(
            "uq_documents_library_sha256",
            "sha256",
            unique=True,
            sqlite_where=text("visibility = 'library'"),
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    owner_id: Mapped[str | None] = mapped_column(ForeignKey("users.id"))
    title: Mapped[str]
    original_filename: Mapped[str]
    storage_key: Mapped[str]
    sha256: Mapped[str] = mapped_column(String(64))
    mime_type: Mapped[str] = mapped_column(default="application/pdf")
    size_bytes: Mapped[int]
    page_count: Mapped[int]
    visibility: Mapped[str] = mapped_column(default="private")
    status: Mapped[str] = mapped_column(default="queued", index=True)
    version: Mapped[int] = mapped_column(default=0)
    created_at: Mapped[datetime] = mapped_column(default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(default=utc_now, onupdate=utc_now)
    deleted_at: Mapped[datetime | None]


class DocumentPage(Base):
    """Cleaned text and quality result of one PDF page."""

    __tablename__ = "document_pages"
    __table_args__ = (
        UniqueConstraint("document_id", "version", "page_number"),
        CheckConstraint(
            "quality IN ('ok', 'blank', 'unreadable')", name="ck_document_pages_quality"
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    version: Mapped[int]
    page_number: Mapped[int]  # 1-based position in the PDF
    page_label: Mapped[str | None]  # number printed on the page
    quality: Mapped[str]
    from_ocr: Mapped[bool]
    ocr_confidence: Mapped[float | None]
    content: Mapped[str] = mapped_column(Text)


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "version", "chunk_index"),
        CheckConstraint("page_end >= page_start", name="ck_chunks_page_range"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    version: Mapped[int]
    chunk_index: Mapped[int]
    page_start: Mapped[int]
    page_end: Mapped[int]
    page_label_start: Mapped[str | None]
    page_label_end: Mapped[str | None]
    from_ocr: Mapped[bool]
    text_hash: Mapped[str] = mapped_column(String(64))
    content: Mapped[str] = mapped_column(Text)
    embedding_model: Mapped[str | None]
    index_version: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(default=utc_now)


class IngestionJob(Base):
    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        Index("ix_ingestion_jobs_document_started", "document_id", "started_at"),
        CheckConstraint(
            "status IN ('running', 'succeeded', 'failed')", name="ck_ingestion_jobs_status"
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    status: Mapped[str] = mapped_column(default="running")
    stage: Mapped[str] = mapped_column(default="extract")
    error_code: Mapped[str | None]
    started_at: Mapped[datetime] = mapped_column(default=utc_now)
    finished_at: Mapped[datetime | None]


class Conversation(Base):
    __tablename__ = "conversations"
    __table_args__ = (Index("ix_conversations_user_updated", "user_id", "updated_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    title: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(default=utc_now)


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        Index("ix_messages_conversation_created", "conversation_id", "created_at"),
        CheckConstraint("role IN ('user', 'assistant')", name="ck_messages_role"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"))
    role: Mapped[str]
    content: Mapped[str] = mapped_column(Text)
    status: Mapped[str | None]  # outcome of an assistant message
    # Statements and page references. Passage text is looked up when shown, so deleting a
    # document also removes its text from old answers' sources.
    answer: Mapped[dict[str, Any] | None] = mapped_column(JSON(none_as_null=True))
    created_at: Mapped[datetime] = mapped_column(default=utc_now)
