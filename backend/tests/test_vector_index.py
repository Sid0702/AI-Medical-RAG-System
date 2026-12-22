import json
from collections.abc import Sequence

import numpy as np
import pytest

pytest.importorskip("faiss")

from medical_rag.retrieval.embeddings import load_local_first
from medical_rag.retrieval.hits import IndexMismatchError
from medical_rag.retrieval.vector_index import VectorIndex

WORDS = ["kidney", "heart", "lung"]
ALL = np.arange(3)


class WordEmbedder:
    """One dimension per known word."""

    def __init__(self, model_name: str = "words") -> None:
        self.model_name = model_name

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        raw = np.array([[t.count(w) + 0.01 for w in WORDS] for t in texts], dtype=np.float32)
        return raw / np.linalg.norm(raw, axis=1, keepdims=True)


@pytest.fixture
def index() -> VectorIndex:
    return VectorIndex.build(["k", "h", "l"], WORDS, WordEmbedder())


def test_saved_index_finds_the_right_chunk(index, tmp_path) -> None:
    index.save(tmp_path)
    hits = VectorIndex.load(tmp_path, "words").search("heart rate", WordEmbedder(), 10, ALL)
    assert [hits[0].chunk_id, len(hits)] == ["h", 3]
    assert hits[0].score == pytest.approx(1)


def test_other_embedding_model_is_rejected(index, tmp_path) -> None:
    index.save(tmp_path)
    with pytest.raises(IndexMismatchError, match="built with words"):
        VectorIndex.load(tmp_path, "other")
    with pytest.raises(IndexMismatchError):
        index.search("heart", WordEmbedder("other"), 1, ALL)


def test_manifest_from_another_index_is_rejected(index, tmp_path) -> None:
    index.save(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["chunk_ids"].pop()
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(IndexMismatchError, match="belong together"):
        VectorIndex.load(tmp_path, "words")


def test_missing_index_has_a_clear_error(tmp_path) -> None:
    with pytest.raises(IndexMismatchError, match="Build it first"):
        VectorIndex.load(tmp_path, "words")


def test_only_allowed_positions_are_searched(index) -> None:
    hits = index.search("heart", WordEmbedder(), 10, np.array([0, 2]))
    assert {hit.chunk_id for hit in hits} == {"k", "l"}
    assert index.search("heart", WordEmbedder(), 10, np.array([], dtype=np.int64)) == []


def test_models_are_only_downloaded_when_missing() -> None:
    calls = []

    def load(local_only: bool) -> str:
        calls.append(local_only)
        if local_only and missing:
            raise OSError("not cached")
        return "model"

    missing = False
    assert load_local_first(load) == "model" and calls == [True]
    missing = True
    assert load_local_first(load) == "model" and calls == [True, True, False]
