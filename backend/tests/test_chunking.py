import pytest

from medical_rag.ingestion.chunking import CleanPage, chunk_pages


def sentences(page: int, count: int = 30) -> str:
    return " ".join(f"Sentence {n} on page {page} explains one fact." for n in range(count))


def test_every_chunk_cites_the_pages_its_text_comes_from() -> None:
    pages = [CleanPage(number, sentences(number)) for number in range(1, 6)]
    chunks = chunk_pages(pages, 500, 100)
    for chunk in chunks:
        for page in pages:
            mentioned = f"on page {page.number} " in chunk.text
            assert mentioned == (chunk.page_start <= page.number <= chunk.page_end)
    assert any(chunk.page_end > chunk.page_start for chunk in chunks)


def test_no_text_is_lost_and_size_is_respected() -> None:
    pages = [CleanPage(number, sentences(number)) for number in range(1, 4)]
    chunks = chunk_pages(pages, 400, 80)
    everything = " ".join(chunk.text for chunk in chunks)
    for page in pages:
        for n in range(30):
            assert f"Sentence {n} on page {page.number} explains one fact." in everything
    assert max(len(chunk.text) for chunk in chunks) <= 400


def test_chunks_do_not_bridge_an_unreadable_page() -> None:
    pages = [CleanPage(1, "One."), CleanPage(2, "", readable=False), CleanPage(3, "Three.")]
    assert [(c.page_start, c.page_end) for c in chunk_pages(pages, 500, 50)] == [(1, 1), (3, 3)]


def test_sentence_continues_across_page_break() -> None:
    pages = [CleanPage(1, "The kidney filters"), CleanPage(2, "blood all day.")]
    [chunk] = chunk_pages(pages, 500, 50)
    assert chunk.text == "The kidney filters blood all day."
    assert (chunk.page_start, chunk.page_end) == (1, 2)


def test_heading_moves_to_the_chunk_with_its_text() -> None:
    page = CleanPage(1, f"{sentences(1, 9)}\n\nTreatment\n\n{sentences(1, 20)}")
    chunks = chunk_pages([page], 450, 50)
    assert not any(chunk.text.endswith("Treatment") for chunk in chunks)


@pytest.mark.parametrize("text", ["x" * 5000, "word " * 1000, "\n\n".join(["ab"] * 2000)])
def test_awkward_text_terminates(text: str) -> None:
    assert chunk_pages([CleanPage(1, text)], 1000, 200)
