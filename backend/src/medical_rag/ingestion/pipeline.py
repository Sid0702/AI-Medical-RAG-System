"""Coordinate reading, OCR, cleaning, chunking and storage of one PDF."""

import hashlib
import logging
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from medical_rag.core.settings import Settings
from medical_rag.ingestion import cleaning, quality
from medical_rag.ingestion.chunking import CleanPage, chunk_pages
from medical_rag.ingestion.layout import Block
from medical_rag.ingestion.ocr import OcrCache, OcrError, OcrResult, run_tesseract
from medical_rag.ingestion.pdf import extract_blocks, ink_coverage, render_png
from medical_rag.ingestion.quality import PageQuality
from medical_rag.storage.models import Chunk, Document, DocumentPage, IngestionJob, utc_now

logger = logging.getLogger(__name__)

OcrEngine = Callable[[bytes], OcrResult]


class IngestionError(RuntimeError):
    """A document could not be processed. `code` is safe to store and show."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Assessment:
    blocks: list[list[Block]]
    pdf_labels: list[str]
    qualities: list[PageQuality]
    lost_letters: bool


@dataclass(frozen=True)
class IngestionReport:
    title: str
    pages: int
    blank: int
    ocr: int
    unreadable: int
    labelled: int
    chunks: int
    skipped: bool = False


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def open_pdf(path: Path) -> Any:
    try:
        pdf = pymupdf.open(path, filetype="pdf")
    except (pymupdf.FileDataError, pymupdf.EmptyFileError) as error:
        raise IngestionError("invalid_pdf", f"{path.name} is not a readable PDF") from error
    if pdf.needs_pass:
        raise IngestionError("encrypted_pdf", f"{path.name} is password protected")
    return pdf


def _plain_text(blocks: list[Block]) -> str:
    return "\n".join(line.text for block in blocks for line in block.lines)


def assess(pdf: Any) -> Assessment:
    """Extract embedded text and grade every page."""
    blocks = [extract_blocks(page) for page in pdf]
    texts = [_plain_text(page_blocks) for page_blocks in blocks]
    stats = [quality.text_stats(text) for text in texts]
    lost_letters = quality.book_has_lost_letters(stats)
    qualities = [
        PageQuality.UNREADABLE
        if quality.is_placeholder(text)
        else quality.assess_page(
            page_stats,
            lost_letters_in_book=lost_letters,
            ink=ink_coverage(page) if page_stats.letters < quality.MIN_LETTERS else 0,
        )
        for page, text, page_stats in zip(pdf, texts, stats, strict=True)
    ]
    blocks = [
        [] if page_quality is PageQuality.UNREADABLE else page_blocks
        for page_blocks, page_quality in zip(blocks, qualities, strict=True)
    ]
    return Assessment(blocks, [page.get_label() for page in pdf], qualities, lost_letters)


def _ocr_pages(
    pdf: Any, page_numbers: list[int], cache: OcrCache, engine: OcrEngine, settings: Settings
) -> dict[int, OcrResult]:
    """OCR pages in parallel, saving each one as soon as it is done."""
    results: dict[int, OcrResult] = {}
    missing = []
    for number in page_numbers:
        cached = cache.load(number)
        if cached is None:
            missing.append(number)
        else:
            results[number] = cached
    batch = settings.ocr_workers * 4
    with ThreadPoolExecutor(settings.ocr_workers) as pool:
        for offset in range(0, len(missing), batch):
            numbers = missing[offset : offset + batch]
            # PyMuPDF is not thread-safe, so pages are rendered here and only OCR is parallel.
            images = [render_png(pdf[number - 1], settings.ocr_dpi) for number in numbers]
            for number, result in zip(numbers, pool.map(engine, images), strict=True):
                cache.save(number, result)
                results[number] = result
            logger.info("OCR %d of %d pages", offset + len(numbers), len(missing))
    return results


def _choose_text(
    assessment: Assessment, ocr: dict[int, OcrResult], min_confidence: float
) -> tuple[list[list[Block]], list[PageQuality], dict[int, float]]:
    """Take OCR text where it is good; otherwise keep undamaged embedded text or give up."""
    blocks = list(assessment.blocks)
    qualities = list(assessment.qualities)
    confidences: dict[int, float] = {}
    for number, result in ocr.items():
        index = number - 1
        embedded = quality.text_stats(_plain_text(blocks[index]))
        recognised = quality.text_stats(_plain_text(result.blocks))
        usable = result.confidence >= min_confidence and not quality.is_damaged(
            recognised, lost_letters_in_book=False
        )
        if usable and recognised.letters > embedded.letters * 0.8 and recognised.letters:
            blocks[index] = result.blocks
            qualities[index] = PageQuality.OK
            confidences[number] = result.confidence
        elif embedded.letters and not quality.is_damaged(
            embedded, lost_letters_in_book=assessment.lost_letters
        ):
            qualities[index] = PageQuality.OK
        else:
            # Pictures without words are blank; words we cannot trust are unreadable.
            has_words = max(embedded.letters, recognised.letters) >= quality.MIN_LETTERS
            qualities[index] = PageQuality.UNREADABLE if has_words else PageQuality.BLANK
            blocks[index] = []
    return blocks, qualities, confidences


def _title(path: Path) -> str:
    return " ".join(path.stem.replace("-", " ").replace("_", " ").split())


def _report(session: Session, document: Document, *, skipped: bool) -> IngestionReport:
    pages = session.scalars(
        select(DocumentPage).where(
            DocumentPage.document_id == document.id, DocumentPage.version == document.version
        )
    ).all()
    chunk_ids = session.scalars(
        select(Chunk.id).where(Chunk.document_id == document.id, Chunk.version == document.version)
    ).all()
    counts = Counter(page.quality for page in pages)
    return IngestionReport(
        title=document.title,
        pages=len(pages),
        blank=counts["blank"],
        ocr=sum(page.from_ocr for page in pages),
        unreadable=counts["unreadable"],
        labelled=sum(page.page_label is not None for page in pages),
        chunks=len(chunk_ids),
        skipped=skipped,
    )


def ingest_pdf(
    path: Path,
    settings: Settings,
    sessions: sessionmaker[Session],
    *,
    document_id: str | None = None,
    force: bool = False,
    ocr_engine: OcrEngine | None = None,
) -> IngestionReport:
    """Process an upload, or a library PDF when no `document_id` is given.

    Unchanged files are skipped unless `force` is set.
    """
    engine = ocr_engine or (
        lambda png: run_tesseract(png, settings.tesseract_cmd, settings.ocr_dpi)
    )
    sha256 = file_sha256(path)
    with sessions() as session:
        if document_id is not None:
            document: Document | None = session.get_one(Document, document_id)
        else:
            document = session.scalar(
                select(Document).where(Document.sha256 == sha256, Document.visibility == "library")
            )
        if document and document.status in ("processed", "indexed") and not force:
            return _report(session, document, skipped=True)
        try:
            pdf = open_pdf(path)
        except IngestionError as error:
            if document:  # an upload already has a row that shows its state
                record_failure(session, document, error.code)
            raise
        if document is None:
            document = Document(
                title=_title(path),
                original_filename=path.name,
                storage_key=path.name,
                sha256=sha256,
                size_bytes=path.stat().st_size,
                page_count=len(pdf),
                visibility="library",
            )
            session.add(document)
        document.page_count = len(pdf)
        document.status = "processing"
        session.flush()
        job = IngestionJob(document_id=document.id)
        session.add(job)
        session.commit()

        try:
            _process(pdf, document, job, settings, session, engine)
        except Exception as error:
            session.rollback()
            document.status = "failed"
            job.status = "failed"
            job.finished_at = utc_now()
            if isinstance(error, IngestionError):
                job.error_code = error.code
            else:
                job.error_code = "ocr_failed" if isinstance(error, OcrError) else "internal_error"
            session.commit()
            raise
        finally:
            pdf.close()
        return _report(session, document, skipped=False)


def record_failure(session: Session, document: Document, code: str) -> None:
    """Mark a document as failed when its job could not do so itself."""
    document.status = "failed"
    job = session.scalar(
        select(IngestionJob).where(
            IngestionJob.document_id == document.id, IngestionJob.status == "running"
        )
    )
    if job is None:
        job = IngestionJob(document_id=document.id)
        session.add(job)
    job.status = "failed"
    job.error_code = code
    job.finished_at = utc_now()
    session.commit()


def _process(
    pdf: Any,
    document: Document,
    job: IngestionJob,
    settings: Settings,
    session: Session,
    engine: OcrEngine,
) -> None:
    assessment = assess(pdf)

    job.stage = "ocr"
    session.commit()
    needs_ocr = [
        index + 1
        for index, page_quality in enumerate(assessment.qualities)
        if page_quality is PageQuality.NEEDS_OCR
    ]
    cache = OcrCache(settings.data_dir / "ocr", document.sha256, settings.ocr_dpi)
    ocr = _ocr_pages(pdf, needs_ocr, cache, engine, settings)
    blocks, qualities, confidences = _choose_text(assessment, ocr, settings.ocr_min_confidence)

    job.stage = "chunk"
    session.commit()
    labels = cleaning.detect_page_labels(blocks, assessment.pdf_labels)
    blocks = cleaning.remove_page_furniture(blocks)
    vocabulary = cleaning.build_vocabulary(blocks)
    texts = [cleaning.page_text(page_blocks, vocabulary) for page_blocks in blocks]

    version = document.version + 1
    # Old rows go in the same transaction that adds the new ones.
    session.execute(delete(Chunk).where(Chunk.document_id == document.id))
    session.execute(delete(DocumentPage).where(DocumentPage.document_id == document.id))
    session.add_all(
        DocumentPage(
            document_id=document.id,
            version=version,
            page_number=index + 1,
            page_label=labels[index],
            quality=qualities[index].value,
            from_ocr=index + 1 in confidences,
            ocr_confidence=confidences.get(index + 1),
            content=text,
        )
        for index, text in enumerate(texts)
    )
    clean_pages = [
        CleanPage(index + 1, text, qualities[index] is not PageQuality.UNREADABLE)
        for index, text in enumerate(texts)
    ]
    chunks = chunk_pages(clean_pages, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise IngestionError("no_text", "No readable text was found")
    session.add_all(
        Chunk(
            document_id=document.id,
            version=version,
            chunk_index=index,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            page_label_start=labels[chunk.page_start - 1],
            page_label_end=labels[chunk.page_end - 1],
            from_ocr=any(n in confidences for n in range(chunk.page_start, chunk.page_end + 1)),
            text_hash=hashlib.sha256(chunk.text.encode()).hexdigest(),
            content=chunk.text,
        )
        for index, chunk in enumerate(chunks)
    )
    document.version = version
    document.status = "processed"
    job.status = "succeeded"
    job.stage = "done"
    job.finished_at = utc_now()
    session.commit()
