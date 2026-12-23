"""Chunk text and page details for search hits."""

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from medical_rag.retrieval.hits import Scope, SearchHit
from medical_rag.storage.models import Chunk, Document


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    document_id: str
    title: str
    content: str
    page_start: int  # position in the PDF
    page_end: int
    page_label_start: str | None  # printed on the page
    page_label_end: str | None

    @property
    def reference(self) -> str:
        """For example: Physiology, PDF pages 450-451 (printed 434-435)."""
        text = f"{self.title}, PDF {_span(str(self.page_start), str(self.page_end))}"
        if self.page_label_start and self.page_label_end:
            printed = _span(self.page_label_start, self.page_label_end).split(" ", 1)[1]
            text += f" (printed {printed})"
        return text


def _span(start: str, end: str) -> str:
    return f"page {start}" if start == end else f"pages {start}-{end}"


def load_passages(session: Session, hits: Sequence[SearchHit], scope: Scope) -> list[Passage]:
    """Return passages in hit order. Chunks of deleted or replaced documents are left out.

    The scope is checked again here, in case an index is out of step with the database.
    """
    rows = session.execute(
        select(Chunk, Document)
        .join(Document)
        .where(
            Chunk.id.in_([hit.chunk_id for hit in hits]),
            Document.id.in_(scope),
            Chunk.version == Document.version,
            Document.status == "indexed",
            Document.deleted_at.is_(None),
        )
    )
    found = {
        chunk.id: Passage(
            chunk.id,
            document.id,
            document.title,
            chunk.content,
            chunk.page_start,
            chunk.page_end,
            chunk.page_label_start,
            chunk.page_label_end,
        )
        for chunk, document in rows
    }
    return [found[hit.chunk_id] for hit in hits if hit.chunk_id in found]
