"""Local text embeddings."""

from collections.abc import Callable, Sequence
from typing import Protocol, TypeVar

import numpy as np
import numpy.typing as npt

Vectors = npt.NDArray[np.float32]


Model = TypeVar("Model")


def load_local_first(load: Callable[[bool], Model]) -> Model:
    """Call `load(local_files_only)`. Go online only for a model that is not on disk yet."""
    try:
        return load(True)
    except OSError:
        return load(False)


class Embedder(Protocol):
    @property
    def model_name(self) -> str: ...

    def embed(self, texts: Sequence[str]) -> Vectors:
        """Return one unit-length vector per text."""
        ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        # Imported here because loading PyTorch takes seconds and most code does not need it.
        from sentence_transformers import SentenceTransformer

        self._name = model_name
        self._batch_size = batch_size
        self._model = load_local_first(
            lambda local: SentenceTransformer(model_name, device="cpu", local_files_only=local)
        )

    @property
    def model_name(self) -> str:
        return self._name

    def embed(self, texts: Sequence[str]) -> Vectors:
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)
