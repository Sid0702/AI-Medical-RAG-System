"""Checks on a model reply that need no model."""

import re
from collections.abc import Sequence

from pydantic import ValidationError

from medical_rag.generation.prompt import ModelReply
from medical_rag.retrieval.keyword_index import STOPWORDS
from medical_rag.retrieval.passages import Passage

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty"
).split()
_WORD_NUMBER = re.compile(rf"\b(?:{'|'.join(_WORDS)})\b")

_DENIAL = re.compile(r"\b(?:not|no|never|cannot|ineffective)\b|n['\u2019]t\b")
_YES_NO = re.compile(
    r"(?:^|[,;.]\s*|\b(?:and|or|but)\s+)"
    r"(?:is|are|was|were|do|does|did|can|could|will|would|has|have)\b"
    r"|\b(?:whether|if)\b"
)
# Words that ask rather than name a subject, so a passage may well phrase them differently.
_ASKING = frozenset(
    """cause causes caused cure cures does effective get gets getting give given happen happens
    help helps prevent prevents respond responds safe safely treat treated treats use used using
    well with without work works""".split()
)
_LETTERS = re.compile(r"[^\W\d_]+")
_STEM = 5  # letters compared, so that "digested" matches "digestion"


class InvalidReplyError(ValueError):
    """The reply breaks a rule. The message is written for the model's second attempt."""


def numbers_in(text: str) -> set[str]:
    found = set()
    for match in _NUMBER.findall(text):
        value = re.sub(r",(?=\d{3}(?!\d))", "", match)  # 1,000 -> 1000
        found.add(value.rstrip("0").rstrip(".") if "." in value else value)
    found.update(str(_WORDS.index(word)) for word in _WORD_NUMBER.findall(text.lower()))
    return found


def parse_reply(raw: str, question: str, passages: Sequence[Passage]) -> ModelReply:
    """Return the reply only if every statement has real sources that contain its figures."""
    try:
        reply = ModelReply.model_validate_json(raw)
    except ValidationError as error:
        raise InvalidReplyError("The reply was not valid JSON in the required format.") from error
    if reply.status != "answered":
        return reply
    if not reply.statements:
        raise InvalidReplyError("The status was answered but there were no statements.")
    for position, statement in enumerate(reply.statements, 1):
        if not statement.text.strip():
            raise InvalidReplyError(f"Statement {position} was empty.")
        if not statement.sources:
            raise InvalidReplyError(f"Statement {position} had no sources.")
        if any(not 1 <= source <= len(passages) for source in statement.sources):
            raise InvalidReplyError(
                f"Statement {position} cited a passage that does not exist."
                f" Only passages 1 to {len(passages)} exist."
            )
        cited = " ".join(passages[source - 1].content for source in statement.sources)
        # Only digits are checked in the statement: words such as "two types" are often a
        # correct count of listed items.
        stated = {n for n in numbers_in(statement.text) if n in _digits(statement.text)}
        if missing := stated - numbers_in(cited) - numbers_in(question):
            raise InvalidReplyError(
                f"Statement {position} contains {', '.join(sorted(missing))},"
                " which its cited passages do not."
            )
    return reply


def denies_the_unmentioned(statement: str, question: str, cited: str) -> bool:
    """Whether a "no" is about something the cited passages never mention.

    Asked "does X cause Y?", a small model turns silence about Y into "X does not cause Y",
    and telling it not to had no effect.
    """
    # Other questions can hold a "cannot" of their own, which a good answer repeats.
    if not (_YES_NO.search(question.lower().strip()) and _DENIAL.search(statement.lower())):
        return False
    asked = set(re.findall(r"\w+", question.lower())) - _ASKING
    subjects = {w for w in re.findall(r"\w+", statement.lower()) if w in asked and len(w) > 3}
    return any(word[:_STEM] not in cited.lower() for word in subjects)


def is_from_memory(statement: str, question: str, cited: str) -> bool:
    """Whether much of the wording is in neither the cited passages nor the question.

    The model sometimes explains a term from its own knowledge and cites a passage that only
    mentions it. Real answers reuse the passage's words: on the tuning questions no more than
    one new word in a statement was missing, against six of seven in an invented definition.
    """
    known = f"{cited} {question}".lower()
    words = {w for w in _LETTERS.findall(statement.lower()) if len(w) > 3 and w not in STOPWORDS}
    new = [word for word in words if word[:_STEM] not in question.lower()]
    missing = [word for word in new if word[:_STEM] not in known]
    return len(missing) >= 3 and len(missing) * 3 >= len(new)


def _digits(text: str) -> set[str]:
    return numbers_in(_WORD_NUMBER.sub(" ", text.lower()))
