"""Decide whether a page's embedded text can be trusted.

Two failures occur in the library: scanned pages without text, and fonts that lose letters
("suractant deciency"). Lost letters show up as an unusually low share of the letter f,
because ligatures such as "fi" and "ff" are what those fonts drop. English medical text
has about 2%; the damaged books are below 0.5%.
"""

import statistics
from dataclasses import dataclass
from enum import StrEnum

MIN_LETTERS = 100
MIN_LETTERS_FOR_RATIO = 800
MIN_PAGES_FOR_BOOK_RATIO = 10
BOOK_MIN_F_SHARE = 0.01
PAGE_MIN_F_SHARE = 0.004
MAX_UNMAPPED_SHARE = 0.05
MIN_INK = 0.01
# Left by preview copies in place of pages they do not contain.
PLACEHOLDER_TEXTS = frozenset({"hidden page"})


class PageQuality(StrEnum):
    OK = "ok"
    BLANK = "blank"
    NEEDS_OCR = "needs_ocr"
    UNREADABLE = "unreadable"


@dataclass(frozen=True)
class TextStats:
    letters: int
    f_share: float
    unmapped_share: float


def text_stats(text: str) -> TextStats:
    lowered = text.lower()
    letters = sum(char.isalpha() for char in lowered)
    f_count = lowered.count("f") + sum(lowered.count(char) for char in "ﬁﬂﬀﬃﬄ")
    unmapped = sum(char == "\ufffd" or "\ue000" <= char <= "\uf8ff" for char in text)
    return TextStats(letters, f_count / max(1, letters), unmapped / max(1, len(text)))


def book_has_lost_letters(pages: list[TextStats]) -> bool:
    shares = [page.f_share for page in pages if page.letters >= MIN_LETTERS_FOR_RATIO]
    return len(shares) >= MIN_PAGES_FOR_BOOK_RATIO and statistics.median(shares) < BOOK_MIN_F_SHARE


def is_damaged(stats: TextStats, *, lost_letters_in_book: bool) -> bool:
    if stats.unmapped_share > MAX_UNMAPPED_SHARE:
        return True
    if stats.letters >= MIN_LETTERS_FOR_RATIO and stats.f_share < PAGE_MIN_F_SHARE:
        return True
    return lost_letters_in_book and stats.letters > 0


def is_placeholder(text: str) -> bool:
    return " ".join(text.lower().split()) in PLACEHOLDER_TEXTS


def assess_page(stats: TextStats, *, lost_letters_in_book: bool, ink: float) -> PageQuality:
    """`ink` matters only for pages with little text; pass 0 for the others."""
    if is_damaged(stats, lost_letters_in_book=lost_letters_in_book):
        return PageQuality.NEEDS_OCR
    if stats.letters < MIN_LETTERS and ink >= MIN_INK:
        return PageQuality.NEEDS_OCR
    return PageQuality.OK if stats.letters else PageQuality.BLANK
