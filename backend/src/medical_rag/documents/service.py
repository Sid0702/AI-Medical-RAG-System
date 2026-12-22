"""Add, list and delete documents."""

import errno
import hashlib
import shutil
import threading
from collections.abc import AsyncIterable
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from medical_rag.accounts import audit
from medical_rag.core.errors import AppError, not_found
from medical_rag.core.settings import Settings
from medical_rag.documents.worker import PENDING, IngestionWorker
from medical_rag.ingestion.render import RenderError, render_page
from medical_rag.retrieval.library import LibraryIndex
from medical_rag.storage.access import readable_by
from medical_rag.storage.files import document_path, uploads_folder
from medical_rag.storage.models import Document, DocumentPage, IngestionJob, new_id

_MAGIC = b"%PDF-"
_MAGIC_WINDOW = 1024  # the PDF format allows some bytes before the marker


@dataclass(frozen=True)
class DocumentInfo:
    document: Document
    error_code: str | None
    unreadable_pages: int


def clean_filename(raw: str) -> str:
    """Name for display only; files are stored under generated names."""
    name = raw.replace("\\", "/").rsplit("/", 1)[-1]
    name = " ".join("".join(c for c in name if c.isprintable()).split())
    stem = name[:-4] if name.lower().endswith(".pdf") else name
    if not stem.strip(". "):
        raise AppError(422, "invalid_filename", "The file needs a name.")
    return f"{stem[:150]}.pdf"


class DocumentService:
    def __init__(
        self,
        settings: Settings,
        sessions: sessionmaker[Session],
        library: LibraryIndex,
        worker: IngestionWorker,
    ) -> None:
        self._settings = settings
        self._sessions = sessions
        self._library = library
        self._worker = worker
        self._adding = threading.Lock()  # two uploads of the same file at once

    async def receive(self, body: AsyncIterable[bytes]) -> tuple[Path, str, int]:
        """Stream an upload to disk, stopping as soon as it is too large or not a PDF."""
        folder = uploads_folder(self._settings)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{new_id()}.part"
        limit = self._settings.max_upload_mb * 1024 * 1024
        digest = hashlib.sha256()
        size = 0
        head = b""
        try:
            with path.open("xb") as file:
                async for part in body:
                    size += len(part)
                    if size > limit:
                        raise AppError(
                            413,
                            "file_too_large",
                            f"The limit is {self._settings.max_upload_mb} MB.",
                        )
                    if len(head) < _MAGIC_WINDOW:
                        head += part[: _MAGIC_WINDOW - len(head)]
                        if len(head) == _MAGIC_WINDOW and _MAGIC not in head:
                            raise _not_a_pdf()
                    digest.update(part)
                    file.write(part)
            if _MAGIC not in head:
                raise _not_a_pdf()
        except OSError as error:
            path.unlink(missing_ok=True)
            if error.errno == errno.ENOSPC:
                raise AppError(507, "storage_full", "There is no space for this file.") from error
            raise
        except BaseException:  # includes a client that disconnects
            path.unlink(missing_ok=True)
            raise
        return path, digest.hexdigest(), size

    def add(
        self, owner_id: str, received: Path, sha256: str, size: int, filename: str
    ) -> tuple[str, bool]:
        """Register a received file. Return its ID and whether it is new.

        A file that someone else uploaded counts as new, so nothing is revealed about it.
        """
        try:
            with self._adding, self._sessions() as session:
                existing = session.scalar(
                    select(Document)
                    .where(Document.sha256 == sha256, readable_by(owner_id))
                    .order_by(Document.owner_id.is_(None))  # their own copy first
                )
                if existing is None:
                    document_id = new_id()
                    document = Document(
                        id=document_id,
                        owner_id=owner_id,
                        title=filename[:-4].replace("_", " "),
                        original_filename=filename,
                        storage_key=f"{document_id}.pdf",
                        sha256=sha256,
                        size_bytes=size,
                        page_count=0,  # known after processing
                    )
                    received.replace(document_path(document, self._settings))
                    session.add(document)
                    audit.record(session, owner_id, "document.upload", "document", document_id)
                    session.commit()
                    self._worker.submit(document_id)
                    return document_id, True
                if existing.status == "failed" and existing.visibility == "private":
                    received.replace(document_path(existing, self._settings))
                    existing.status = "queued"
                    session.commit()
                    self._worker.submit(existing.id)
                return existing.id, False
        finally:
            received.unlink(missing_ok=True)

    def all(self, user_id: str) -> list[DocumentInfo]:
        with self._sessions() as session:
            documents = session.scalars(
                select(Document).where(readable_by(user_id)).order_by(Document.title)
            ).all()
            return [self._info(session, document) for document in documents]

    def get(self, user_id: str, document_id: str) -> DocumentInfo:
        with self._sessions() as session:
            document = _find(session, user_id, document_id)
            return self._info(session, document)

    def page_image(self, user_id: str, document_id: str, page_number: int) -> bytes:
        """The page as it looks in the PDF, for checking a citation."""
        with self._sessions() as session:
            document = _find(session, user_id, document_id)
            if not 1 <= page_number <= document.page_count:
                raise not_found("Page")
            path = document_path(document, self._settings)
        try:
            return render_page(path, page_number)
        except RenderError as error:
            raise AppError(422, "page_not_drawable", "This page cannot be shown.") from error

    def delete(self, user_id: str, document_id: str) -> None:
        """Remove an upload with its text, file, OCR results and index entries."""
        with self._sessions() as session:
            document = _find(session, user_id, document_id)
            if document.visibility == "library":
                raise AppError(403, "library_document", "Library books cannot be deleted here.")
            if document.status in PENDING:
                raise AppError(409, "still_processing", "Wait until processing has finished.")
            path = document_path(document, self._settings)
            sha256 = document.sha256
            session.delete(document)  # pages, chunks and jobs go with it
            audit.record(session, user_id, "document.delete", "document", document_id)
            session.flush()
            others = session.scalar(select(func.count()).where(Document.sha256 == sha256))
            session.commit()
        # From here on nothing can be cited from it, even before the index is rewritten.
        path.unlink(missing_ok=True)
        if not others:  # OCR results are shared by equal files
            shutil.rmtree(self._settings.data_dir / "ocr" / sha256, ignore_errors=True)
        self._library.refresh()

    @staticmethod
    def _info(session: Session, document: Document) -> DocumentInfo:
        error_code = None
        if document.status == "failed":
            error_code = session.scalar(
                select(IngestionJob.error_code)
                .where(IngestionJob.document_id == document.id)
                .order_by(IngestionJob.started_at.desc())
                .limit(1)
            )
        unreadable = session.scalar(
            select(func.count())
            .select_from(DocumentPage)
            .where(DocumentPage.document_id == document.id, DocumentPage.quality == "unreadable")
        )
        return DocumentInfo(document, error_code, unreadable or 0)


def _find(session: Session, user_id: str, document_id: str) -> Document:
    """Other people's documents look exactly like ones that do not exist."""
    document = session.scalar(
        select(Document).where(Document.id == document_id, readable_by(user_id))
    )
    if document is None:
        raise not_found("Document")
    return document


def _not_a_pdf() -> AppError:
    return AppError(415, "not_a_pdf", "Only PDF files can be uploaded.")
