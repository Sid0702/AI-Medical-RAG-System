from alembic import command
from sqlalchemy import text
from test_ingestion_pipeline import alembic_config

from medical_rag.storage.database import create_database_engine


def test_upgrade_keeps_the_chunks_of_existing_documents(tmp_path) -> None:
    """Rebuilding `documents` must not delete what refers to it."""
    url = f"sqlite:///{(tmp_path / 'old.db').as_posix()}"
    config = alembic_config(url)
    command.upgrade(config, "0002")
    engine = create_database_engine(url)
    now = "2026-01-01 00:00:00"
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO documents VALUES ('d', 't', 'f', 's', 'x', 'm', 1, 1, 'library',"
                f" 'indexed', 1, '{now}', '{now}', NULL)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO chunks (id, document_id, version, chunk_index, page_start, page_end,"
                " from_ocr, text_hash, content, created_at)"
                f" VALUES ('c', 'd', 1, 0, 1, 1, 0, 'h', 'text', '{now}')"
            )
        )
    engine.dispose()
    command.upgrade(config, "head")
    command.downgrade(config, "0002")
    command.upgrade(config, "head")
    with create_database_engine(url).connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM chunks")) == 1
        assert connection.scalar(text("SELECT owner_id FROM documents")) is None
