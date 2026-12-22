from pathlib import Path

import pymupdf
import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import inspect, select
from sqlalchemy.orm import Session, sessionmaker

from medical_rag.core.settings import Settings
from medical_rag.ingestion.layout import Block, Line
from medical_rag.ingestion.ocr import OcrError, OcrResult, parse_tsv, run_tesseract
from medical_rag.ingestion.pipeline import IngestionError, ingest_pdf
from medical_rag.storage.database import create_database_engine, create_session_factory
from medical_rag.storage.models import Base, Chunk, Document, DocumentPage, IngestionJob

ROOT = Path(__file__).parents[2]
OCR_TEXT = "Scanned page about infant fever and the function of fluids for affected families. " * 3


def alembic_config(url: str) -> Config:
    config = Config(ROOT / "alembic.ini")
    config.set_main_option("script_location", str(ROOT / "backend/migrations"))
    config.set_main_option("sqlalchemy.url", url)
    return config


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        database_url=f"sqlite:///{(tmp_path / 'data/app.db').as_posix()}",
        chunk_size=300,
        chunk_overlap=50,
    )


@pytest.fixture
def sessions(settings: Settings) -> sessionmaker[Session]:
    command.upgrade(alembic_config(settings.database_url), "head")
    return create_session_factory(create_database_engine(settings.database_url))


@pytest.fixture
def book(tmp_path: Path) -> Path:
    """Two text pages, one scanned page and one blank page."""
    pdf = pymupdf.open()
    for number in (1, 2):
        page = pdf.new_page()
        for row in range(8):
            page.insert_text((72, 120 + 20 * row), f"Fact {row} of page {number} for the reader.")
    scan = pdf.new_page()
    for y in range(80, 700, 14):
        scan.draw_rect(pymupdf.Rect(60, y, 540, y + 6), color=(0, 0, 0), fill=(0, 0, 0))
    pdf.new_page()
    path = tmp_path / "Small_Test-Book.pdf"
    pdf.save(path)
    return path


class FakeOcr:
    def __init__(self, confidence: float = 90, fail: bool = False) -> None:
        self.calls = 0
        self.confidence = confidence
        self.fail = fail

    def __call__(self, png: bytes) -> OcrResult:
        self.calls += 1
        if self.fail:
            raise OcrError("broken")
        return OcrResult([Block((Line(0.1, 0.3, 0.9, 0.32, OCR_TEXT),))], self.confidence)


def test_ingestion_stores_pages_chunks_and_job(book, settings, sessions) -> None:
    report = ingest_pdf(book, settings, sessions, ocr_engine=FakeOcr())
    assert (report.title, report.pages, report.ocr, report.blank) == ("Small Test Book", 4, 1, 1)
    with sessions() as session:
        document = session.scalars(select(Document)).one()
        assert (document.status, document.visibility, document.version) == (
            "processed",
            "library",
            1,
        )
        chunks = session.scalars(select(Chunk).order_by(Chunk.chunk_index)).all()
        assert chunks[-1].from_ocr and chunks[-1].page_end == 3
        assert not chunks[0].from_ocr and chunks[0].page_start == 1
        assert session.scalars(select(IngestionJob)).one().status == "succeeded"


def test_unchanged_book_is_skipped_and_force_replaces_it(book, settings, sessions) -> None:
    engine = FakeOcr()
    first = ingest_pdf(book, settings, sessions, ocr_engine=engine)
    assert ingest_pdf(book, settings, sessions, ocr_engine=engine).skipped
    again = ingest_pdf(book, settings, sessions, force=True, ocr_engine=engine)
    assert (again.chunks, engine.calls) == (first.chunks, 1)  # OCR came from the cache
    with sessions() as session:
        assert {chunk.version for chunk in session.scalars(select(Chunk))} == {2}


def test_uncertain_ocr_is_not_indexed(book, settings, sessions) -> None:
    report = ingest_pdf(book, settings, sessions, ocr_engine=FakeOcr(confidence=20))
    assert report.unreadable == 1
    with sessions() as session:
        page = session.scalars(select(DocumentPage).where(DocumentPage.page_number == 3)).one()
        assert page.content == ""


def test_failure_is_recorded_and_can_be_retried(book, settings, sessions) -> None:
    with pytest.raises(OcrError):
        ingest_pdf(book, settings, sessions, ocr_engine=FakeOcr(fail=True))
    with sessions() as session:
        assert session.scalars(select(Document)).one().status == "failed"
        assert session.scalars(select(IngestionJob)).one().error_code == "ocr_failed"
    assert not ingest_pdf(book, settings, sessions, ocr_engine=FakeOcr()).skipped


def test_invalid_pdf_is_rejected(tmp_path, settings, sessions) -> None:
    path = tmp_path / "fake.pdf"
    path.write_bytes(b"not a pdf")
    with pytest.raises(IngestionError) as error:
        ingest_pdf(path, settings, sessions)
    assert error.value.code == "invalid_pdf"


def test_power_of_ten_is_not_flattened(tmp_path, settings, sessions) -> None:
    pdf = pymupdf.open()
    pdf.new_page().insert_htmlbox(
        pymupdf.Rect(72, 150, 500, 300), "Counts above 10<sup>6</sup> per mL are significant."
    )
    path = tmp_path / "powers.pdf"
    pdf.save(path)
    ingest_pdf(path, settings, sessions)
    with sessions() as session:
        assert "10^6 per mL" in session.scalars(select(Chunk)).one().content


def test_tesseract_tsv_is_grouped_into_lines() -> None:
    header = "level page_num block_num par_num line_num word_num left top width height conf text"
    rows = [
        "1 1 0 0 0 0 0 0 1000 2000 -1 ",
        "5 1 1 1 1 1 100 200 80 20 90 Renal",
        "5 1 1 1 1 2 190 200 80 20 80 failure",
        "5 1 1 1 2 1 100 230 80 20 70 occurs",
    ]
    result = parse_tsv("\n".join("\t".join(row.split(" ")) for row in [header, *rows]))
    assert [line.text for line in result.blocks[0].lines] == ["Renal failure", "occurs"]
    assert result.blocks[0].lines[0].x1 == pytest.approx(0.27)
    assert result.confidence == 80


def test_missing_tesseract_has_a_clear_error() -> None:
    with pytest.raises(OcrError, match="TESSERACT_CMD"):
        run_tesseract(b"", "no-such-tesseract-binary", 300)


def test_migrations_match_models_and_can_be_reversed(settings) -> None:
    config = alembic_config(settings.database_url)
    command.upgrade(config, "head")
    engine = create_database_engine(settings.database_url)
    with engine.connect() as connection:
        assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []
    command.downgrade(config, "base")
    assert inspect(engine).get_table_names() == ["alembic_version"]
