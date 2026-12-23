import pytest

pytest.importorskip("faiss")

from test_vector_index import WordEmbedder

from medical_rag.retrieval.hits import IndexMismatchError, Scope, SearchHit
from medical_rag.retrieval.hybrid import HybridSearcher, fuse
from medical_rag.retrieval.keyword_index import KeywordIndex, match_expression
from medical_rag.retrieval.vector_index import VectorIndex

TEXTS = {
    "cap": "Cradle cap is seborrheic dermatitis in infants. The kidney is unaffected.",
    "kidney": "The kidney filters blood. Kidney disease is common.",
    "arrestin": "The receptor binds β-arrestin after 2.5 mg.",
}

DOCUMENTS = ["d-cap", "d-kidney", "d-arrestin"]
ALL: Scope = frozenset(DOCUMENTS)


@pytest.fixture
def keywords(tmp_path) -> KeywordIndex:
    return KeywordIndex.build(tmp_path, list(TEXTS), list(TEXTS.values()), DOCUMENTS)


def ids(hits: list[SearchHit]) -> list[str]:
    return [hit.chunk_id for hit in hits]


def test_rare_terms_symbols_and_word_forms_match(keywords) -> None:
    assert ids(keywords.search("What is cradle cap?", 5, ALL)) == ["cap"]
    assert ids(keywords.search("β-arrestin", 5, ALL)) == ["arrestin"]
    assert ids(keywords.search("infant", 5, ALL)) == ["cap"]
    assert ids(keywords.search("kidneys", 5, ALL)) == ["kidney", "cap"]


@pytest.mark.parametrize("query", ['" OR *', "NEAR(a b)", "content:kidney -cap", "what is the", ""])
def test_query_syntax_is_treated_as_plain_text(keywords, query) -> None:
    keywords.search(query, 5, ALL)


def test_unknown_words_ignore_word_forms_and_numbers(keywords) -> None:
    assert keywords.unknown_words("Do infants get mpox in 2022?", ALL) == ["get", "mpox"]


def test_question_without_topic_words_has_no_expression() -> None:
    assert match_expression("What is the") is None


def test_index_for_other_chunks_is_rejected(keywords, tmp_path) -> None:
    KeywordIndex.load(tmp_path, list(TEXTS))
    with pytest.raises(IndexMismatchError, match="different chunks"):
        KeywordIndex.load(tmp_path, ["cap"])
    with pytest.raises(IndexMismatchError, match="Build it first"):
        KeywordIndex.load(tmp_path / "missing", list(TEXTS))


def test_rebuilding_replaces_the_old_content(keywords, tmp_path) -> None:
    KeywordIndex.build(tmp_path, ["new"], ["lung"], ["d-cap"])
    assert KeywordIndex.load(tmp_path, ["new"]).search("kidney lung", 5, ALL)[0].chunk_id == "new"


def test_fusion_prefers_chunks_found_by_both() -> None:
    first = [SearchHit("a", 9), SearchHit("both", 1)]
    second = [SearchHit("b", 0.1), SearchHit("both", 0.05)]
    assert ids(fuse([first, second], 2)) == ["both", "a"]


def test_hybrid_search_reports_the_best_similarity(keywords) -> None:
    embedder = WordEmbedder()
    vectors = VectorIndex.build(list(TEXTS), list(TEXTS.values()), embedder)
    result = HybridSearcher(vectors, keywords, embedder, DOCUMENTS).search("kidney cradle", 3, ALL)
    assert set(ids(result.hits)) == set(TEXTS)
    assert result.best_similarity == pytest.approx(1, abs=0.01)


def test_weak_evidence_needs_low_similarity_and_missing_words(keywords) -> None:
    class Unrelated(WordEmbedder):
        def embed(self, texts):
            vectors = super().embed(texts)
            return vectors if len(texts) > 1 else vectors[:, ::-1] * 0.1

    embedder = Unrelated()
    vectors = VectorIndex.build(list(TEXTS), list(TEXTS.values()), embedder)
    searcher = HybridSearcher(vectors, keywords, embedder, DOCUMENTS)
    assert searcher.search("best pizza recipe", 3, ALL).is_weak
    assert not searcher.search("What is cradle cap?", 3, ALL).is_weak


def test_reranker_moves_the_best_passage_up(keywords) -> None:
    class PrefersArrestin:
        def score(self, query, texts):
            return [float("arrestin" in text) for text in texts]

    embedder = WordEmbedder()
    vectors = VectorIndex.build(list(TEXTS), list(TEXTS.values()), embedder)
    plain = HybridSearcher(vectors, keywords, embedder, DOCUMENTS).search("kidney cradle", 3, ALL)
    reranked = HybridSearcher(vectors, keywords, embedder, DOCUMENTS, PrefersArrestin()).search(
        "kidney cradle", 3, ALL
    )
    before, after = (ids(result.hits).index("arrestin") for result in (plain, reranked))
    assert after < before
    assert set(ids(reranked.hits)) == set(TEXTS)


def test_nothing_outside_the_scope_is_found_or_revealed(keywords) -> None:
    embedder = WordEmbedder()
    vectors = VectorIndex.build(list(TEXTS), list(TEXTS.values()), embedder)
    searcher = HybridSearcher(vectors, keywords, embedder, DOCUMENTS)
    result = searcher.search("What is cradle cap of the kidney?", 3, frozenset({"d-kidney"}))
    assert ids(result.hits) == ["kidney"]
    # "cradle" is only in another document, so it must look unknown, not known but hidden.
    assert result.unknown_words == ["cradle", "cap"]
    assert not keywords.has_all_words("cradle cap", frozenset({"d-kidney"}))

    nothing = searcher.search("cradle cap", 3, frozenset())
    assert nothing.hits == [] and nothing.is_weak
