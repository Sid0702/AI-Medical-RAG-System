import pymupdf
import pytest

from medical_rag.ingestion.layout import Block, Line, reading_order
from medical_rag.ingestion.pdf import extract_blocks, ink_coverage
from medical_rag.ingestion.quality import (
    PageQuality,
    TextStats,
    assess_page,
    book_has_lost_letters,
    is_placeholder,
    text_stats,
)

GOOD = TextStats(letters=2000, f_share=0.021, unmapped_share=0)


def block(text: str, x0: float, y0: float, x1: float) -> Block:
    return Block((Line(x0, y0, x1, y0 + 0.02, text),))


def test_left_column_is_read_before_right_even_if_stored_last() -> None:
    stored = [
        block("right", 0.51, 0.2, 0.9),
        block("heading", 0.1, 0.1, 0.9),
        block("left", 0.1, 0.3, 0.49),
        block("table across", 0.1, 0.5, 0.9),
        block("right below", 0.51, 0.6, 0.9),
        block("left below", 0.1, 0.7, 0.49),
    ]
    order = [b.lines[0].text for b in reading_order(stored)]
    assert order == ["heading", "left", "right", "table across", "left below", "right below"]


def test_rotated_side_text_is_left_out() -> None:
    page = pymupdf.open().new_page()
    page.insert_text((100, 200), "Body text of the page")
    page.insert_text((560, 400), "Colposcopy", rotate=90)
    assert [b.lines[0].text for b in extract_blocks(page)] == ["Body text of the page"]


def test_ink_separates_blank_from_pale_scan() -> None:
    blank = pymupdf.open().new_page()
    pale = pymupdf.open().new_page()
    for y in range(50, 750, 14):
        pale.draw_rect(pymupdf.Rect(60, y, 540, y + 5), color=(0.75,) * 3, fill=(0.75,) * 3)
    dark_cover = pymupdf.open().new_page()
    dark_cover.draw_rect(dark_cover.rect, color=(0, 0, 0), fill=(0, 0, 0))
    assert ink_coverage(blank) == 0
    assert ink_coverage(dark_cover) < 0.01
    assert ink_coverage(pale) > 0.01


@pytest.mark.parametrize(
    ("stats", "lost", "ink", "expected"),
    [
        (GOOD, False, 0, PageQuality.OK),
        (GOOD, True, 0, PageQuality.NEEDS_OCR),
        (TextStats(2000, 0.001, 0), False, 0, PageQuality.NEEDS_OCR),
        (TextStats(2000, 0.02, 0.2), False, 0, PageQuality.NEEDS_OCR),
        (TextStats(0, 0, 0), False, 0.2, PageQuality.NEEDS_OCR),
        (TextStats(0, 0, 0), False, 0.0, PageQuality.BLANK),
        (TextStats(20, 0, 0), False, 0.002, PageQuality.OK),
    ],
)
def test_assess_page(stats: TextStats, lost: bool, ink: float, expected: PageQuality) -> None:
    assert assess_page(stats, lost_letters_in_book=lost, ink=ink) is expected


def test_book_with_lost_letters_is_detected() -> None:
    intact = text_stats("Insufficient surfactant affects the function of infant lungs. " * 20)
    damaged = text_stats("Insucient suractant aects the unction o inant lungs. " * 20)
    assert book_has_lost_letters([damaged] * 20)
    assert not book_has_lost_letters([intact] * 20)


def test_ligature_characters_count_as_f() -> None:
    assert text_stats("ﬁﬂ").f_share == 1


def test_preview_placeholder() -> None:
    assert is_placeholder(" Hidden  page\n")
    assert not is_placeholder("Hidden page structure of the skin")
