"""Question in, cited answer or a clear refusal out."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Protocol

from medical_rag.generation.ollama import LanguageModel, LanguageModelError
from medical_rag.generation.prompt import build_messages, reply_schema
from medical_rag.generation.safety import asks_for_personal_advice
from medical_rag.generation.validation import (
    InvalidReplyError,
    denies_the_unmentioned,
    is_from_memory,
    parse_reply,
)
from medical_rag.retrieval.hits import Scope, SearchHit, SearchResult
from medical_rag.retrieval.passages import Passage

ATTEMPTS = 2


class Status(StrEnum):
    ANSWERED = "answered"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    PERSONAL_ADVICE = "personal_advice"
    FAILED = "failed"


class Stage(StrEnum):
    SEARCHING = "searching"
    WRITING = "writing"
    CORRECTING = "correcting"


def _ignore(_stage: Stage) -> None:
    pass


MESSAGES = {
    Status.INSUFFICIENT_EVIDENCE: "The library does not contain enough evidence to answer this.",
    Status.PERSONAL_ADVICE: (
        "This asks for advice about a particular person, which this tool cannot give. Please ask"
        " a doctor or pharmacist. If it may be urgent, call your local emergency number now."
    ),
    Status.FAILED: "No reliable answer could be produced. Please try again.",
}


@dataclass(frozen=True)
class CitedStatement:
    text: str
    sources: list[int]  # positions in Answer.citations, starting at 1


@dataclass(frozen=True)
class Answer:
    status: Status
    message: str = ""
    statements: list[CitedStatement] = field(default_factory=list)
    citations: list[Passage] = field(default_factory=list)
    error_code: str | None = None
    model_calls: int = 0
    dropped: int = 0  # statements removed because their sources do not support them


class Searcher(Protocol):
    def search(self, query: str, limit: int, scope: Scope) -> SearchResult: ...


class AnswerService:
    def __init__(
        self,
        searcher: Searcher,
        load_passages: Callable[[Sequence[SearchHit], Scope], list[Passage]],
        model: LanguageModel,
        passage_count: int = 3,
    ) -> None:
        self._searcher = searcher
        self._load_passages = load_passages
        self._model = model
        self._passage_count = passage_count

    def answer(
        self, question: str, scope: Scope, on_stage: Callable[[Stage], None] = _ignore
    ) -> Answer:
        """Answer from the documents in `scope` only.

        `on_stage` hears what is happening, since a local model takes a while."""
        if asks_for_personal_advice(question):
            return _declined(Status.PERSONAL_ADVICE)
        on_stage(Stage.SEARCHING)
        result = self._searcher.search(question, self._passage_count, scope)
        if result.unknown_words:
            # The model would otherwise fit a name it knows, such as a newer drug, onto a
            # passage about something similar and cite the book for it.
            return Answer(
                Status.INSUFFICIENT_EVIDENCE,
                f"The library does not mention: {', '.join(result.unknown_words)}."
                " Check the spelling or use another word.",
            )
        passages = [] if result.is_weak else self._load_passages(result.hits, scope)
        if not passages:
            return _declined(Status.INSUFFICIENT_EVIDENCE)

        messages = build_messages(question, passages)
        for attempt in range(1, ATTEMPTS + 1):
            on_stage(Stage.WRITING if attempt == 1 else Stage.CORRECTING)
            try:
                raw = self._model.complete_json(messages, reply_schema())
            except LanguageModelError:
                return _declined(Status.FAILED, attempt, "model_unavailable")
            try:
                reply = parse_reply(raw, question, passages)
            except InvalidReplyError as error:
                messages = [
                    *messages,
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"{error} Correct the reply."},
                ]
                continue
            if reply.status != "answered":
                return _declined(Status(reply.status), attempt)
            merged: dict[str, list[int]] = {}
            dropped = 0
            for statement in reply.statements:  # small models repeat themselves
                cited = " ".join(passages[source - 1].content for source in statement.sources)
                if denies_the_unmentioned(statement.text, question, cited) or is_from_memory(
                    statement.text, question, cited
                ):
                    dropped += 1
                    continue
                merged.setdefault(statement.text.strip(), []).extend(statement.sources)
            if not merged:
                declined = _declined(Status.INSUFFICIENT_EVIDENCE, attempt)
                return replace(declined, dropped=dropped)
            answer = _with_citations(list(merged.items()), passages, attempt)
            return replace(answer, dropped=dropped)
        return _declined(Status.FAILED, ATTEMPTS, "invalid_reply")


def _declined(status: Status, model_calls: int = 0, error_code: str | None = None) -> Answer:
    return Answer(status, MESSAGES[status], error_code=error_code, model_calls=model_calls)


def _with_citations(
    statements: list[tuple[str, list[int]]], passages: list[Passage], model_calls: int
) -> Answer:
    """Keep only cited passages and number them in the order they are first used."""
    used = list(dict.fromkeys(source for _, sources in statements for source in sources))
    renumbered = {source: position for position, source in enumerate(used, 1)}
    return Answer(
        Status.ANSWERED,
        statements=[
            CitedStatement(text, sorted({renumbered[source] for source in sources}))
            for text, sources in statements
        ],
        citations=[passages[source - 1] for source in used],
        model_calls=model_calls,
    )
