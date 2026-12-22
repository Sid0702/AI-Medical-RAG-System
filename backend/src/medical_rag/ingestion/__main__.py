"""Command line: `python -m medical_rag.ingestion check|run [BOOK ...]`.

`document ID` processes one upload; the API starts it as a separate process.
"""

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

from medical_rag.core.settings import Settings, get_settings
from medical_rag.ingestion.ocr import OcrError
from medical_rag.ingestion.pipeline import IngestionError, assess, ingest_pdf, open_pdf
from medical_rag.storage.database import create_database_engine, create_session_factory
from medical_rag.storage.files import document_path
from medical_rag.storage.models import Document


def _select_books(folder: Path, names: list[str]) -> list[Path]:
    available = {path.stem.lower(): path for path in sorted(folder.glob("*.pdf"))}
    if not names:
        return list(available.values())
    unknown = [name for name in names if name.lower() not in available]
    if unknown:
        raise SystemExit(f"Not found in {folder}: {', '.join(unknown)}")
    return [available[name.lower()] for name in names]


def _check(books: list[Path]) -> int:
    print(f"{'book':<45}{'pages':>6}{'ok':>6}{'blank':>6}{'ocr':>6}{'bad':>5}  verdict")
    for path in books:
        with open_pdf(path) as pdf:
            result = assess(pdf)
        counts = Counter(page.value for page in result.qualities)
        if result.lost_letters:
            verdict = "damaged text"
        elif counts["needs_ocr"] > len(result.qualities) / 2:
            verdict = "scanned"
        else:
            verdict = "good"
        print(
            f"{path.stem[:44]:<45}{len(result.qualities):>6}{counts['ok']:>6}"
            f"{counts['blank']:>6}{counts['needs_ocr']:>6}"
            f"{counts['unreadable']:>5}  {verdict}",
            flush=True,
        )
    return 0


def _run(books: list[Path], settings: Settings, force: bool) -> int:
    sessions = create_session_factory(create_database_engine(settings.database_url))
    failures = 0
    print(
        f"{'book':<45}{'pages':>6}{'blank':>6}{'ocr':>6}{'bad':>5}"
        f"{'labels':>7}{'chunks':>8}  status"
    )
    for path in books:
        try:
            report = ingest_pdf(path, settings, sessions, force=force)
        except (IngestionError, OcrError) as error:
            failures += 1
            print(f"{path.stem[:44]:<45} failed: {error}", flush=True)
            continue
        print(
            f"{report.title[:44]:<45}{report.pages:>6}{report.blank:>6}{report.ocr:>6}"
            f"{report.unreadable:>5}{report.labelled:>7}{report.chunks:>8}  "
            f"{'unchanged' if report.skipped else 'processed'}",
            flush=True,
        )
    return 1 if failures else 0


def _document(document_id: str, settings: Settings) -> int:
    sessions = create_session_factory(create_database_engine(settings.database_url))
    with sessions() as session:
        document = session.get_one(Document, document_id)
        path = document_path(document, settings)
    try:
        ingest_pdf(path, settings, sessions, document_id=document_id)
    except (IngestionError, OcrError):
        return 1  # the reason is stored with the job
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m medical_rag.ingestion")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="grade page quality without saving anything")
    run = commands.add_parser("run", help="extract, OCR, chunk and store books")
    run.add_argument("--force", action="store_true", help="process unchanged books again")
    commands.add_parser("document", help="process one upload").add_argument("id")
    for command in (check, run):
        command.add_argument("books", nargs="*", help="file names without .pdf; default: all")
    arguments = parser.parse_args()

    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(message)s")
    if arguments.command == "document":
        return _document(arguments.id, settings)
    books = _select_books(settings.pdf_dir, arguments.books)
    if arguments.command == "check":
        return _check(books)
    return _run(books, settings, arguments.force)


if __name__ == "__main__":
    sys.exit(main())
