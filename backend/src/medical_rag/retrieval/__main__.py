"""Command line: `python -m medical_rag.retrieval BOOK [BOOK ...]` makes books searchable.

Stop the API first: it keeps its own copy of the index in memory.
"""

import argparse
import sys
import time

from sqlalchemy import select

from medical_rag.core.settings import get_settings
from medical_rag.retrieval.library import create_library
from medical_rag.storage.database import create_database_engine, create_session_factory
from medical_rag.storage.models import Document


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m medical_rag.retrieval")
    parser.add_argument("books", nargs="+", help="file names without .pdf, added to the index")
    names = [f"{book}.pdf" for book in parser.parse_args().books]

    settings = get_settings()
    sessions = create_session_factory(create_database_engine(settings.database_url))
    with sessions() as session:
        found = {
            document.original_filename: document.id
            for document in session.scalars(
                select(Document).where(
                    Document.original_filename.in_(names),
                    Document.visibility == "library",
                    Document.status.in_(("processed", "indexed")),
                )
            )
        }
    if missing := sorted(set(names) - set(found)):
        raise SystemExit(f"Not ingested yet: {', '.join(missing)}")

    library = create_library(settings, sessions)
    started = time.perf_counter()
    chunks = library.refresh(add=list(found.values()))
    print(f"{chunks} chunks searchable after {time.perf_counter() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
