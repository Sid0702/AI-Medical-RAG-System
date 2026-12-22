from alembic import context

from medical_rag.core.settings import get_settings
from medical_rag.storage.database import create_database_engine
from medical_rag.storage.models import Base

url = context.config.get_main_option("sqlalchemy.url") or get_settings().database_url
engine = create_database_engine(url)
with engine.connect() as connection:
    # Rebuilding a table drops the old one. With foreign keys on, that would delete every row
    # that refers to it, such as all chunks of all documents.
    connection.exec_driver_sql("PRAGMA foreign_keys=OFF")
    connection.commit()
    # Batch mode lets SQLite alter tables by rebuilding them.
    context.configure(connection=connection, target_metadata=Base.metadata, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()
        broken = connection.exec_driver_sql("PRAGMA foreign_key_check").first()
        if broken:
            raise RuntimeError(f"Migration left rows without their parent in {broken[0]}")
engine.dispose()
