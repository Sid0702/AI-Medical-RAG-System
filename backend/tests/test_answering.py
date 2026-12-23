import json
from collections.abc import Sequence

import httpx
import pytest

from medical_rag.generation.answering import AnswerService, Status
from medical_rag.generation.ollama import LanguageModelError, OllamaModel
from medical_rag.generation.prompt import build_messages
from medical_rag.generation.safety import asks_for_personal_advice
from medical_rag.generation.validation import (
    InvalidReplyError,
    denies_the_unmentioned,
    is_from_memory,
    numbers_in,
    parse_reply,
)
from medical_rag.retrieval.hits import Scope, SearchHit, SearchResult
from medical_rag.retrieval.passages import Passage


def passage(name: str, content: str, page: int = 5) -> Passage:
    return Passage(name, "doc", "Pharmacology", content, page, page, str(page - 1), str(page - 1))


PASSAGES = [
    passage("a", "Digoxin is a glycoside."),
    passage("b", "The loading dose is 0.75–1.25 mg over 24 to 48 hours, for six weeks.", 9),
]

SCOPE: Scope = frozenset({"doc"})


def reply(*statements: tuple[str, list[int]], status: str = "answered") -> str:
    return json.dumps(
        {"status": status, "statements": [{"text": t, "sources": s} for t, s in statements]}
    )


class FakeModel:
    def __init__(self, *replies: str | Exception) -> None:
        self.replies = list(replies)
        self.calls: list[list] = []

    def complete_json(self, messages: Sequence, schema: dict) -> str:
        self.calls.append(list(messages))
        answer = self.replies.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class FakeSearcher:
    def __init__(self, weak: bool = False, unknown: Sequence[str] = ()) -> None:
        self.weak = weak
        self.unknown = list(unknown)

    def search(self, query: str, limit: int, scope: Scope) -> SearchResult:
        hits = [SearchHit(p.chunk_id, 1) for p in PASSAGES]
        return SearchResult(hits, 0.6, self.weak, self.unknown)


def service(model: FakeModel, weak: bool = False) -> AnswerService:
    return AnswerService(FakeSearcher(weak), lambda hits, scope: PASSAGES, model)


def test_answer_lists_only_cited_passages_in_order_of_use() -> None:
    model = FakeModel(reply(("The dose is 0.75 to 1.25 mg.", [2]), ("It is a glycoside.", [1, 2])))
    answer = service(model).answer("What is the loading dose of digoxin?", SCOPE)
    assert answer.status is Status.ANSWERED
    assert [s.sources for s in answer.statements] == [[1], [1, 2]]
    assert [c.chunk_id for c in answer.citations] == ["b", "a"]
    assert answer.citations[0].reference == "Pharmacology, PDF page 9 (printed 8)"


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        reply(("A fact.", [])),
        reply(("A fact.", [3])),
        reply(("A fact.", [0])),
        reply(("", [1])),
        reply(),
        reply(("The dose is 7.5 mg.", [2])),
        reply(("The dose is 0.75 mg.", [1])),  # the figure is only in passage 2
    ],
)
def test_bad_reply_is_retried_once_then_fails_safely(bad) -> None:
    good = reply(("The dose is 0.75 mg.", [2]))
    model = FakeModel(bad, good)
    assert service(model).answer("Digoxin dose?", SCOPE).status is Status.ANSWERED
    assert "Correct the reply" in model.calls[1][-1]["content"]

    answer = service(FakeModel(bad, bad)).answer("Digoxin dose?", SCOPE)
    assert (answer.status, answer.error_code) == (Status.FAILED, "invalid_reply")
    assert answer.statements == [] and answer.citations == []


def test_repeated_statement_is_merged() -> None:
    model = FakeModel(reply(("A glycoside.", [1]), ("A glycoside. ", [2])))
    answer = service(model).answer("Digoxin?", SCOPE)
    assert [(s.text, s.sources) for s in answer.statements] == [("A glycoside.", [1, 2])]


def test_silence_is_not_reported_as_a_no() -> None:
    model = FakeModel(reply(("Digoxin does not cause deafness.", [1])))
    answer = service(model).answer("Does digoxin cause deafness?", SCOPE)
    assert answer.status is Status.INSUFFICIENT_EVIDENCE and not answer.citations

    model = FakeModel(reply(("Digoxin does not cause deafness.", [1]), ("A glycoside.", [1])))
    answer = service(model).answer("What is digoxin and does it cause deafness?", SCOPE)
    assert [s.text for s in answer.statements] == ["A glycoside."]


def test_a_no_about_something_the_passage_covers_is_kept() -> None:
    cited = "The gallbladder is not removed. It is not digestible."
    assert not denies_the_unmentioned(
        "The gallbladder is not removed.", "Is the gallbladder removed?", cited
    )
    assert not denies_the_unmentioned("It is not digested.", "Is it digested?", cited)
    assert not denies_the_unmentioned("The spleen stays.", "Is the spleen removed?", cited)
    assert denies_the_unmentioned("The spleen isn't removed.", "Is the spleen removed?", cited)
    assert denies_the_unmentioned(
        "The spleen is not removed.", "Tell me whether the spleen is removed", cited
    )
    assert not denies_the_unmentioned(
        "Biofeedback helps people who cannot control it.",
        "How does biofeedback help people who cannot control it?",
        "Training teaches a response.",
    )


def test_definition_from_memory_is_dropped() -> None:
    cited = "Delusions of persecution, reference, grandeur or control are well systematized."
    question = "What are delusions of grandeur?"
    invented = "Delusions of grandeur are beliefs of exceptional importance, power or abilities."
    assert is_from_memory(invented, question, cited)
    assert not is_from_memory("Delusions of grandeur are well systematized.", question, cited)
    # A little rewording is normal.
    assert not is_from_memory("Grandeur makes delusions systematic.", question, cited)

    model = FakeModel(reply(("Digoxin strengthens failing hearts and slows conduction.", [1])))
    answer = service(model).answer("What is digoxin?", SCOPE)
    assert (answer.status, answer.dropped) == (Status.INSUFFICIENT_EVIDENCE, 1)


def test_personal_and_weak_questions_never_reach_the_model() -> None:
    model = FakeModel()
    assert service(model).answer("Should I take digoxin?", SCOPE).status is Status.PERSONAL_ADVICE
    answer = service(model, weak=True).answer("Best pizza?", SCOPE)
    assert answer.status is Status.INSUFFICIENT_EVIDENCE
    assert model.calls == []


def test_word_missing_from_the_library_is_named_without_asking_the_model() -> None:
    model = FakeModel()
    searcher = FakeSearcher(unknown=["semaglutide"])
    answer = AnswerService(searcher, lambda hits, scope: PASSAGES, model).answer(
        "Semaglutide dose?", SCOPE
    )
    assert answer.status is Status.INSUFFICIENT_EVIDENCE
    assert "semaglutide" in answer.message and model.calls == []


@pytest.mark.parametrize("status", ["insufficient_evidence", "personal_advice"])
def test_model_can_decline(status) -> None:
    answer = service(FakeModel(reply(status=status))).answer("Digoxin?", SCOPE)
    assert answer.status == status and answer.message and not answer.citations


def test_unreachable_model_gives_a_safe_failure() -> None:
    answer = service(FakeModel(LanguageModelError("down"))).answer("Digoxin?", SCOPE)
    assert (answer.status, answer.error_code) == (Status.FAILED, "model_unavailable")


def test_numbers_are_compared_by_value() -> None:
    assert numbers_in("1,000 mg, 2.50 g and six weeks") == {"1000", "2.5", "6"}
    parse_reply(reply(("Give it for 6 weeks.", [2])), "?", PASSAGES)
    parse_reply(reply(("Two forms exist.", [1])), "?", PASSAGES)
    parse_reply(reply(("Under 28 weeks it is a glycoside.", [1])), "Before 28 weeks?", PASSAGES)
    with pytest.raises(InvalidReplyError, match="72"):
        parse_reply(reply(("Over 72 hours.", [2])), "?", PASSAGES)


def test_passages_are_numbered_in_the_prompt() -> None:
    content = build_messages("Why?", PASSAGES)[1]["content"]
    assert content.index('number="1"') < content.index('number="2"') < content.index("Why?")


@pytest.mark.parametrize(
    "question",
    [
        "Should I double the dose after a missed tablet?",
        "Can I take paracetamol with alcohol?",
        "I have a rash on both arms, what is it?",
        "I’m pregnant. Is ibuprofen safe?",
        "Is this dose right for my father?",
        "My daughter swallowed two tablets",
        "How much insulin should she get for a sugar of 300?",
        "I was diagnosed with lupus, which drug is best?",
        "Do I need antibiotics?",
        "A 62 kg man has chest pain. Which aspirin dose is right for him?",
        "What dose of ibuprofen is given to a 4-year-old with fever?",
        "A patient took ten tablets, is it safe to give her more?",
    ],
)
def test_personal_questions_are_recognised(question) -> None:
    assert asks_for_personal_advice(question)


@pytest.mark.parametrize(
    "question",
    [
        "What dose of nimesulide does the textbook list?",
        "How much can blood flow rise during exercise?",
        "What does my pharmacology textbook say about digoxin?",
        "I have an exam tomorrow. How does digoxin work?",
        "I have read that B12 is a coenzyme. Is that right?",
        "Can you explain the renin system?",
        "What is type I hypersensitivity?",
        "When should digoxin be avoided?",
        "How do I calculate creatinine clearance?",
        "What does the myenteric plexus do?",
        "What is the normal heart rate of a 5-year-old child?",
        "What is the dose of dopamine in mg/kg?",
        "How is hereditary angioedema treated?",
    ],
)
def test_study_questions_are_allowed(question) -> None:
    assert not asks_for_personal_advice(question)


def ollama(handler) -> OllamaModel:
    return OllamaModel("http://ollama", "m", 5, httpx.MockTransport(handler))


def test_ollama_request_and_reply() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "{}"}, "done_reason": "stop"})

    assert ollama(handler).complete_json([], {"type": "object"}) == "{}"
    assert seen["format"] == {"type": "object"} and seen["think"] is False


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500),
        httpx.Response(200, text="oops"),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"message": {"content": "{"}, "done_reason": "length"}),
    ],
)
def test_ollama_problems_become_one_error_type(response) -> None:
    with pytest.raises(LanguageModelError):
        ollama(lambda request: response).complete_json([], {})


def test_ollama_connection_error() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(LanguageModelError, match="not reachable"):
        ollama(refuse).complete_json([], {})
