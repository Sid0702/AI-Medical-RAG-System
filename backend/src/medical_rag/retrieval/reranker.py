"""Score question and passage together, which is slower but more exact than comparing vectors."""

from collections.abc import Sequence
from typing import Protocol

from medical_rag.retrieval.embeddings import load_local_first


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return one score per text; higher fits the query better."""
        ...


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        # Imported here because loading PyTorch takes seconds and most code does not need it.
        from sentence_transformers import CrossEncoder

        self._model = load_local_first(
            lambda local: CrossEncoder(model_name, device="cpu", local_files_only=local)
        )

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        scores = self._model.predict([(query, text) for text in texts], show_progress_bar=False)
        return [float(score) for score in scores]


def create_reranker(model_name: str) -> Reranker | None:
    """An empty name turns reranking off."""
    return CrossEncoderReranker(model_name) if model_name else None
