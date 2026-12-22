"""Process uploads one at a time in the background.

Reading the PDF happens in a separate program, so a file that crashes or hangs the PDF library
cannot take the API down and long books do not slow down other requests.
"""

import logging
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from medical_rag.ingestion.pipeline import record_failure
from medical_rag.retrieval.library import LibraryIndex
from medical_rag.storage.models import Document

logger = logging.getLogger(__name__)

PENDING = ("queued", "processing", "processed")


class SubprocessIngestion:
    """Runs `python -m medical_rag.ingestion document ID`."""

    def __init__(self, timeout_minutes: int) -> None:
        self._timeout = timeout_minutes * 60
        self._process: subprocess.Popen[bytes] | None = None
        self._stopped = False
        self._lock = threading.Lock()

    def __call__(self, document_id: str) -> None:
        with self._lock:
            if self._stopped:
                return
            self._process = subprocess.Popen(
                [sys.executable, "-m", "medical_rag.ingestion", "document", document_id],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        try:
            self._process.wait(self._timeout)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            if self._process and self._process.poll() is None:
                self._process.kill()


class IngestionWorker:
    def __init__(
        self,
        sessions: sessionmaker[Session],
        library: LibraryIndex,
        ingest: Callable[[str], None],
    ) -> None:
        self._sessions = sessions
        self._library = library
        self._ingest = ingest
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="ingestion")
        self._stopping = False

    def submit(self, document_id: str) -> None:
        self._pool.submit(self._run, document_id)

    def resume(self) -> None:
        """Queue uploads that a stop or crash interrupted. OCR done before is reused."""
        with self._sessions() as session:
            waiting = session.scalars(
                select(Document.id)
                .where(Document.visibility == "private", Document.status.in_(PENDING))
                .order_by(Document.created_at)
            ).all()
        for document_id in waiting:
            self.submit(document_id)

    def stop(self, stop_ingest: Callable[[], None]) -> None:
        self._stopping = True  # first, so that a stopped document is not taken for a failed one
        stop_ingest()
        self._pool.shutdown(wait=True, cancel_futures=True)

    def _run(self, document_id: str) -> None:
        try:
            self._ingest(document_id)
            if self._stopping:
                return  # an unfinished document is picked up at the next start
            if self._status(document_id) == "processed":
                self._library.refresh(add=[document_id])
            elif self._status(document_id) in ("queued", "processing"):
                self._fail(document_id, "processing_stopped")
        except Exception:
            logger.exception("Processing failed", extra={"document_id": document_id})
            self._fail(document_id, "internal_error")
        logger.info(
            "Processing finished",
            extra={"document_id": document_id, "outcome": self._status(document_id)},
        )

    def _status(self, document_id: str) -> str | None:
        with self._sessions() as session:
            return session.scalar(select(Document.status).where(Document.id == document_id))

    def _fail(self, document_id: str, code: str) -> None:
        with self._sessions() as session:
            document = session.get(Document, document_id)
            if document:
                record_failure(session, document, code)
