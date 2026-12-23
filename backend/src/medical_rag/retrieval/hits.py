"""Types shared by the indexes."""

from dataclasses import dataclass, field

# IDs of the documents a search may use. Every search takes one, so none can forget it.
Scope = frozenset[str]


class IndexMismatchError(RuntimeError):
    """A stored index does not fit the current model, its metadata or the other index."""


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    score: float  # higher is better; the scale depends on the index


@dataclass(frozen=True)
class SearchResult:
    hits: list[SearchHit]
    best_similarity: float  # highest cosine similarity in the library; shows topic fit
    is_weak: bool = False  # nothing in the library seems to be about the question
    unknown_words: list[str] = field(default_factory=list)  # absent from the searched documents
