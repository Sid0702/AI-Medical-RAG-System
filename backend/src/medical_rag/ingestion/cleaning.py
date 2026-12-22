"""Remove page furniture and rebuild paragraphs."""

import re
from collections import Counter

from medical_rag.ingestion.layout import Block, Line

HEADER_ZONE = 0.13
FOOTER_ZONE = 0.90
NEIGHBOUR_PAGES = 6
MIN_NEIGHBOUR_REPEATS = 2
SAME_POSITION = 0.006
WATERMARK_PAGE_SHARE = 0.2
MIN_PAGES_FOR_WATERMARK = 10
MIN_LABEL_SUPPORT = 3
MIN_PDF_LABEL_CHECKS = 5
PDF_LABEL_AGREEMENT = 0.8
CELL_GAP = 0.02

_CONTROL = re.compile(r"[\x00-\x08\x0e-\x1f\x7f]")
_LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}
_SPLIT_LIGATURE = re.compile(r"(?<=[A-Za-z])([ﬀﬁﬂﬃﬄ]) (?=[a-z])")
_WORD = re.compile(r"[a-z]+(?:-[a-z]+)*")
_LINE_END_HYPHEN = re.compile(r"([A-Za-z]+)-$")
_NEXT_WORD = re.compile(r"[a-z]+")
_PAGE_NUMBER_LINE = re.compile(r"[\W_]*(?:\d{1,4}|[ivxlc]{1,7})[\W_]*", re.IGNORECASE)
_EDGE_NUMBER = re.compile(r"^\D?(\d{1,4})(?=\s|$)|(?:^|\s)(\d{1,4})$")

Page = list[Block]


def _normalised(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", text)).strip().lower()


def _in_margin(line: Line) -> bool:
    return line.y1 <= HEADER_ZONE or line.y0 >= FOOTER_ZONE


def detect_page_labels(pages: list[Page], pdf_labels: list[str]) -> list[str | None]:
    """Find the printed page numbers.

    A number at the edge of a header or footer counts only if nearby pages agree on the same
    distance between printed number and PDF position. Labels stored in the PDF are used when
    they match the printed ones, because they also cover numbers such as `828.e1`. Call this
    before `remove_page_furniture`, which removes the numbers.
    """
    offsets: list[set[int]] = []
    for index, page in enumerate(pages):
        found = set()
        for block in page:
            for line in block.lines:
                if _in_margin(line):
                    for match in _EDGE_NUMBER.finditer(line.text.strip()):
                        found.add(int(match.group(1) or match.group(2)) - index)
        offsets.append(found)

    checks = [
        int(label) - index in offsets[index]
        for index, label in enumerate(pdf_labels)
        if label.isdigit() and offsets[index]
    ]
    if len(checks) >= MIN_PDF_LABEL_CHECKS and sum(checks) >= PDF_LABEL_AGREEMENT * len(checks):
        return [label or None for label in pdf_labels]

    detected: list[int | None] = []
    for index in range(len(pages)):
        nearby = offsets[max(0, index - NEIGHBOUR_PAGES) : index + NEIGHBOUR_PAGES + 1]
        support = Counter(offset for page_offsets in nearby for offset in page_offsets)
        own = [(support[o], o) for o in offsets[index] if support[o] >= MIN_LABEL_SUPPORT]
        if own:
            detected.append(index + max(own)[1])
            continue
        before = Counter(o for s in offsets[max(0, index - NEIGHBOUR_PAGES) : index] for o in s)
        after = Counter(o for s in offsets[index + 1 : index + NEIGHBOUR_PAGES + 1] for o in s)
        both = [(before[o] + after[o], o) for o in before if after[o]]
        best = max(both, default=(0, 0))
        detected.append(index + best[1] if best[0] >= MIN_LABEL_SUPPORT else None)

    return [None if n is None or n < 1 else str(n) for n in detected]


def remove_page_furniture(pages: list[Page]) -> list[Page]:
    """Drop running headers, footers, page numbers, margin tabs and watermarks.

    A header must repeat at the same height on nearby pages. That keeps headings such as
    "Treatment" that merely happen to start a page.
    """
    margin_lines: list[dict[str, list[float]]] = []
    page_counts: Counter[str] = Counter()
    for page in pages:
        in_margin: dict[str, list[float]] = {}
        texts = set()
        for block in page:
            for line in block.lines:
                key = _normalised(line.text)
                # Exact text: "Figure 7.2" and "Figure 7.3" are not one repeated watermark.
                texts.add(line.text.strip())
                if _in_margin(line):
                    in_margin.setdefault(key, []).append(line.y0)
        margin_lines.append(in_margin)
        page_counts.update(texts)

    watermarks = {
        text
        for text, count in page_counts.items()
        if len(pages) >= MIN_PAGES_FOR_WATERMARK
        and count >= WATERMARK_PAGE_SHARE * len(pages)
        and len(text) >= 8
    }

    def is_furniture(index: int, line: Line) -> bool:
        if line.text.strip() in watermarks:
            return True
        if not _in_margin(line):
            return False
        if _PAGE_NUMBER_LINE.fullmatch(line.text):
            return True
        key = _normalised(line.text)
        start = max(0, index - NEIGHBOUR_PAGES)
        repeats = sum(
            any(abs(y - line.y0) <= SAME_POSITION for y in margin_lines[other].get(key, []))
            for other in range(start, min(len(pages), index + NEIGHBOUR_PAGES + 1))
            if other != index
        )
        return repeats >= MIN_NEIGHBOUR_REPEATS

    cleaned = []
    for index, page in enumerate(pages):
        kept = (
            Block(tuple(line for line in block.lines if not is_furniture(index, line)))
            for block in page
            if not block.is_margin_note
        )
        cleaned.append([block for block in kept if block.lines])
    return cleaned


def fix_characters(text: str) -> str:
    text = _SPLIT_LIGATURE.sub(r"\1", text)
    for ligature, letters in _LIGATURES.items():
        text = text.replace(ligature, letters)
    text = re.sub("\u00ad$", "-", text.rstrip())  # soft hyphen at a line end is a word break
    return re.sub(r"\s+", " ", _CONTROL.sub("", text.replace("\u00ad", ""))).strip()


def build_vocabulary(pages: list[Page]) -> Counter[str]:
    """Count words, used to decide whether a line-end hyphen belongs to the word."""
    words: Counter[str] = Counter()
    for page in pages:
        for block in page:
            for line in block.lines:
                words.update(_WORD.findall(fix_characters(line.text).lower()))
    return words


def join_lines(first: str, second: str, vocabulary: Counter[str]) -> str:
    hyphen = _LINE_END_HYPHEN.search(first)
    continuation = _NEXT_WORD.match(second)
    if hyphen and continuation:
        head, tail = hyphen.group(1).lower(), continuation.group()
        joined, hyphenated = vocabulary[head + tail], vocabulary[f"{head}-{tail}"]
        # With no evidence either way, two ordinary words are a compound ("retinol-binding").
        two_words = min(len(head), len(tail)) >= 4 and min(vocabulary[head], vocabulary[tail]) >= 3
        if hyphenated > joined or (joined == hyphenated == 0 and two_words):
            return first + second
        return first[:-1] + second
    return f"{first} {second}"


def _rows(block: Block) -> list[list[Line]]:
    """Group lines that sit side by side, as table cells do."""
    rows: list[list[Line]] = []
    for line in block.lines:
        middle = (line.y0 + line.y1) / 2
        if rows and rows[-1][-1].y0 < middle < rows[-1][-1].y1 and line.x0 >= rows[-1][-1].x0:
            rows[-1].append(line)
        else:
            rows.append([line])
    return rows


def block_text(block: Block, vocabulary: Counter[str]) -> str:
    rows = _rows(block)

    def cells(row: list[Line]) -> list[str]:
        joined = [fix_characters(row[0].text)]
        for previous, line in zip(row, row[1:], strict=False):
            text = fix_characters(line.text)
            if line.x0 - previous.x1 >= CELL_GAP:
                joined.append(text)
            else:
                joined[-1] = f"{joined[-1]} {text}"
        return [cell for cell in joined if cell]

    table = [cells(row) for row in rows]
    if sum(len(row) > 1 for row in table) >= 2:
        return "\n".join(" | ".join(row) for row in table if row)
    text = ""
    for row in table:
        line_text = " ".join(row)
        if line_text:
            text = join_lines(text, line_text, vocabulary) if text else line_text
    return text


def page_text(page: Page, vocabulary: Counter[str]) -> str:
    return "\n\n".join(text for block in page if (text := block_text(block, vocabulary)))
