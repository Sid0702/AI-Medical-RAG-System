"""BM25 keyword index in its own SQLite file, next to the vector index.

SQLite's FTS5 is part of Python, stays on disk and ranks with BM25, so nothing has to be
loaded into memory or scanned per question.
"""

import hashlib
import json
import re
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from medical_rag.retrieval.hits import IndexMismatchError, Scope, SearchHit

_FILE = "keywords.sqlite"
_WORD = re.compile(r"\w+")
# Question words that carry no topic. Everything else is searched, however short.
STOPWORDS = frozenset(
    """a an and are as at be been by can could did do does for from had has have how i if in is
    it its may might of on or should that the their them there these they this to was were what
    when where which who whom whose why will with would""".split()
)


_LAYOUT = "2"  # change it when the table changes, so that older files are rebuilt
_IN_SCOPE = "document_id IN (SELECT value FROM json_each(?))"


def fingerprint(chunk_ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join([_LAYOUT, *chunk_ids]).encode()).hexdigest()


def _json(scope: Scope) -> str:
    return json.dumps(sorted(scope))


def topic_words(query: str) -> list[str]:
    words = dict.fromkeys(_WORD.findall(query.lower()))
    return [word for word in words if word not in STOPWORDS]


def match_expression(query: str, operator: str = "OR") -> str | None:
    """Turn free text into a safe FTS5 query. With OR any word may match and BM25 ranks."""
    return f" {operator} ".join(f'"{word}"' for word in topic_words(query)) or None


class KeywordIndex:
    def __init__(self, path: Path) -> None:
        self._path = path

    @classmethod
    def build(
        cls,
        folder: Path,
        chunk_ids: Sequence[str],
        texts: Sequence[str],
        document_ids: Sequence[str],
    ) -> "KeywordIndex":
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / _FILE
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.executescript(
                """
                BEGIN;
                DROP TABLE IF EXISTS chunks;
                DROP TABLE IF EXISTS meta;
                CREATE VIRTUAL TABLE chunks
                    USING fts5(chunk_id UNINDEXED, document_id UNINDEXED, content,
                               tokenize = 'porter unicode61');
                CREATE TABLE meta (fingerprint TEXT NOT NULL);
                """
            )
            connection.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?)",
                zip(chunk_ids, document_ids, texts, strict=True),
            )
            connection.execute("INSERT INTO meta VALUES (?)", (fingerprint(chunk_ids),))
        return cls(path)

    @classmethod
    def load(cls, folder: Path, chunk_ids: Sequence[str]) -> "KeywordIndex":
        """Open the index and check that it covers exactly these chunks."""
        index = cls(folder / _FILE)
        if not index._path.is_file():
            raise IndexMismatchError(f"No keyword index in {folder}. Build it first.")
        with closing(index._connect()) as connection:
            stored = connection.execute("SELECT fingerprint FROM meta").fetchone()
        if stored != (fingerprint(chunk_ids),):
            raise IndexMismatchError("Keyword and vector index cover different chunks")
        return index

    def search(self, query: str, limit: int, scope: Scope) -> list[SearchHit]:
        expression = match_expression(query)
        if expression is None:
            return []
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT chunk_id, -bm25(chunks) FROM chunks WHERE chunks MATCH ?"
                f" AND {_IN_SCOPE} ORDER BY bm25(chunks), rowid LIMIT ?",
                (expression, _json(scope), limit),
            ).fetchall()
        return [SearchHit(chunk_id, score) for chunk_id, score in rows]

    def texts(self, chunk_ids: Sequence[str]) -> list[str]:
        """Chunk texts in the order asked for."""
        marks = ", ".join("?" * len(chunk_ids))
        with closing(self._connect()) as connection:
            found = dict(
                connection.execute(
                    f"SELECT chunk_id, content FROM chunks WHERE chunk_id IN ({marks})",
                    list(chunk_ids),
                ).fetchall()
            )
        return [found[chunk_id] for chunk_id in chunk_ids]

    def has_all_words(self, query: str, scope: Scope) -> bool:
        """Whether a single chunk contains every topic word of the query."""
        expression = match_expression(query, "AND")
        if expression is None:
            return False
        with closing(self._connect()) as connection:
            row = connection.execute(
                f"SELECT 1 FROM chunks WHERE chunks MATCH ? AND {_IN_SCOPE} LIMIT 1",
                (expression, _json(scope)),
            ).fetchone()
        return row is not None

    def unknown_words(self, query: str, scope: Scope) -> list[str]:
        """Topic words that appear in none of these documents. Bare numbers are not topics.

        Users see these words, so looking beyond the scope would reveal what is in documents
        that belong to others.
        """
        allowed = _json(scope)
        with closing(self._connect()) as connection:
            return [
                word
                for word in topic_words(query)
                if not word.isdigit()
                and not connection.execute(
                    f"SELECT 1 FROM chunks WHERE chunks MATCH ? AND {_IN_SCOPE} LIMIT 1",
                    (f'"{word}"', allowed),
                ).fetchone()
            ]

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(f"{self._path.absolute().as_uri()}?mode=ro", uri=True)
