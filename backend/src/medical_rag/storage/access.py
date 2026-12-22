"""Who may see which document. Every query for a user goes through here."""

from sqlalchemy import ColumnElement, or_, select
from sqlalchemy.orm import Session

from medical_rag.retrieval.hits import Scope
from medical_rag.storage.models import Document


def readable_by(user_id: str) -> ColumnElement[bool]:
    """The user's own documents and the shared library. Administrators get no exception."""
    return or_(Document.visibility == "library", Document.owner_id == user_id)


def search_scope(session: Session, user_id: str) -> Scope:
    return frozenset(
        session.scalars(
            select(Document.id).where(readable_by(user_id), Document.status == "indexed")
        )
    )


def library_scope(session: Session) -> Scope:
    """For command-line tools, which act for nobody in particular."""
    return frozenset(
        session.scalars(
            select(Document.id).where(
                Document.visibility == "library", Document.status == "indexed"
            )
        )
    )
