"""FAISS index stored together with the metadata needed to trust it.

The folder holds `index.faiss` and `manifest.json`. They are only valid as a pair: vector
number n belongs to chunk ID n in the manifest.
"""

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import numpy.typing as npt

from medical_rag.retrieval.embeddings import Embedder
from medical_rag.retrieval.hits import IndexMismatchError, SearchHit

Positions = npt.NDArray[np.int64]

_INDEX_FILE = "index.faiss"
_MANIFEST_FILE = "manifest.json"


def index_folder(data_dir: Path, embedding_model: str) -> Path:
    return data_dir / "indexes" / embedding_model.replace("/", "--")


class VectorIndex:
    def __init__(self, index: Any, chunk_ids: list[str], embedding_model: str) -> None:
        self._index = index
        self.chunk_ids = chunk_ids
        self.embedding_model = embedding_model

    @classmethod
    def build(
        cls, chunk_ids: Sequence[str], texts: Sequence[str], embedder: Embedder
    ) -> "VectorIndex":
        if not chunk_ids or len(chunk_ids) != len(texts):
            raise ValueError("Every chunk needs one ID and one text")
        vectors = embedder.embed(texts)
        index = faiss.IndexFlatIP(vectors.shape[1])  # inner product of unit vectors = cosine
        index.add(vectors)
        return cls(index, list(chunk_ids), embedder.model_name)

    def updated(
        self, chunk_ids: Sequence[str], texts: Sequence[str], embedder: Embedder
    ) -> "VectorIndex":
        """Return an index of exactly these chunks, embedding only the ones not held yet."""
        self._check_model(embedder)
        position = {chunk_id: n for n, chunk_id in enumerate(self.chunk_ids)}
        added = [n for n, chunk_id in enumerate(chunk_ids) if chunk_id not in position]
        kept = [n for n, chunk_id in enumerate(chunk_ids) if chunk_id in position]
        vectors = np.empty((len(chunk_ids), self._index.d), dtype=np.float32)
        if kept:
            existing = self._index.reconstruct_n(0, self._index.ntotal)
            vectors[kept] = existing[[position[chunk_ids[n]] for n in kept]]
        if added:
            vectors[added] = embedder.embed([texts[n] for n in added])
        index = faiss.IndexFlatIP(self._index.d)
        index.add(vectors)
        return VectorIndex(index, list(chunk_ids), self.embedding_model)

    def _check_model(self, embedder: Embedder) -> None:
        if embedder.model_name != self.embedding_model:
            raise IndexMismatchError("Query and index use different embedding models")

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        manifest = folder / _MANIFEST_FILE
        # Without its manifest an index is not loadable, so a crash cannot leave a mixed pair.
        manifest.unlink(missing_ok=True)
        (folder / _INDEX_FILE).write_bytes(faiss.serialize_index(self._index).tobytes())
        manifest.write_text(
            json.dumps(
                {
                    "embedding_model": self.embedding_model,
                    "dimension": self._index.d,
                    "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "chunk_ids": self.chunk_ids,
                }
            ),
            encoding="utf-8",
        )

    @staticmethod
    def remove(folder: Path) -> None:
        (folder / _MANIFEST_FILE).unlink(missing_ok=True)
        (folder / _INDEX_FILE).unlink(missing_ok=True)

    @classmethod
    def load(cls, folder: Path, embedding_model: str) -> "VectorIndex":
        try:
            manifest = json.loads((folder / _MANIFEST_FILE).read_text(encoding="utf-8"))
            data = np.frombuffer((folder / _INDEX_FILE).read_bytes(), dtype=np.uint8)
        except FileNotFoundError as error:
            raise IndexMismatchError(f"No complete index in {folder}. Build it first.") from error
        if manifest["embedding_model"] != embedding_model:
            raise IndexMismatchError(
                f"Index was built with {manifest['embedding_model']}, not {embedding_model}"
            )
        index = faiss.deserialize_index(data)
        if index.d != manifest["dimension"] or index.ntotal != len(manifest["chunk_ids"]):
            raise IndexMismatchError("Index file and manifest do not belong together")
        return cls(index, manifest["chunk_ids"], embedding_model)

    def search(
        self, query: str, embedder: Embedder, limit: int, positions: Positions
    ) -> list[SearchHit]:
        """Search only the chunks at these positions. Scores are cosine similarities."""
        self._check_model(embedder)
        if not len(positions):
            return []
        allowed = faiss.SearchParameters(  # type: ignore[call-arg]
            sel=faiss.IDSelectorBatch(positions)
        )
        scores, found = self._index.search(embedder.embed([query]), limit, params=allowed)
        return [
            SearchHit(self.chunk_ids[position], float(score))
            for score, position in zip(scores[0], found[0], strict=True)
            if position >= 0
        ]
