"""Split cleaned pages into overlapping chunks that know which pages they come from."""

import re
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

HEADING_LENGTH = 80
_SENTENCE_END = re.compile(r"[.!?][\"')\]]?\s+(?=[A-Z0-9(\u2022])")


@dataclass(frozen=True)
class CleanPage:
    number: int  # 1-based PDF position
    text: str
    readable: bool = True


@dataclass(frozen=True)
class TextChunk:
    page_start: int
    page_end: int
    text: str


def _best_end(text: str, start: int, limit: int, minimum: int) -> int:
    """Prefer a paragraph end, then a sentence end, then a space."""
    if limit >= len(text):
        return len(text)
    end = text.rfind("\n\n", minimum, limit)
    if end != -1:
        # Do not leave a heading at the end of a chunk, away from its text.
        previous = text.rfind("\n\n", start, end)
        last = text[previous + 2 : end]
        if previous >= minimum and len(last) <= HEADING_LENGTH and last[-1:] not in ".:;?!":
            return previous
        return end
    sentences = [match.end() for match in _SENTENCE_END.finditer(text, minimum, limit)]
    if sentences:
        return sentences[-1]
    space = max(text.rfind(" ", minimum, limit), text.rfind("\n", minimum, limit))
    return space if space != -1 else limit


def _overlap_start(text: str, start: int, end: int, overlap: int) -> int:
    """Begin the next chunk at a sentence or word near `end - overlap`."""
    earliest = max(start + 1, end - overlap)
    paragraph = text.find("\n\n", earliest, end)
    if paragraph != -1 and paragraph + 2 < end:
        return paragraph + 2
    sentence = _SENTENCE_END.search(text, earliest, end)
    if sentence and sentence.end() < end:
        return sentence.end()
    space = text.find(" ", earliest, end)
    return space + 1 if space != -1 and space + 1 < end else end


def _chunk_run(pages: Sequence[CleanPage], size: int, overlap: int) -> Iterator[TextChunk]:
    text = ""
    starts = []
    for page in pages:
        if text:
            # A sentence running over the page break stays in one paragraph.
            text += "\n\n" if text[-1] in ".!?:" or not page.text[0].islower() else " "
        starts.append(len(text))
        text += page.text

    start = 0
    while start < len(text):
        end = _best_end(text, start, start + size, start + size // 2)
        content = text[start:end]
        stripped = content.strip()
        if stripped:
            first = start + len(content) - len(content.lstrip())
            last = first + len(stripped) - 1
            yield TextChunk(
                pages[bisect_right(starts, first) - 1].number,
                pages[bisect_right(starts, last) - 1].number,
                stripped,
            )
        if end >= len(text):
            break
        start = _overlap_start(text, start, end, overlap)


def chunk_pages(pages: Sequence[CleanPage], size: int, overlap: int) -> list[TextChunk]:
    """Chunk consecutive pages. Chunks never bridge an unreadable page."""
    chunks: list[TextChunk] = []
    run: list[CleanPage] = []
    for page in pages:
        if not page.readable:
            if run:
                chunks.extend(_chunk_run(run, size, overlap))
            run = []
        elif page.text:
            run.append(page)
    if run:
        chunks.extend(_chunk_run(run, size, overlap))
    return chunks
