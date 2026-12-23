from collections import Counter

from medical_rag.ingestion.cleaning import (
    block_text,
    detect_page_labels,
    fix_characters,
    join_lines,
    page_text,
    remove_page_furniture,
)
from medical_rag.ingestion.layout import Block, Line


def line(text: str, y: float, x0: float = 0.1, x1: float = 0.9) -> Line:
    return Line(x0, y, x1, y + 0.02, text)


def body(text: str, y: float = 0.4) -> Block:
    return Block((line(text, y),))


def texts(page: list[Block]) -> list[str]:
    return [item.text for b in page for item in b.lines]


def test_running_header_page_number_and_watermark_are_removed() -> None:
    pages = [
        [
            body("Chapter 5 Renal Physiology", 0.04),
            body(f"Unique sentence {word}"),
            body("example-books.com", 0.5),
            body(str(100 + i), 0.95),
        ]
        for i, word in enumerate("alpha beta gamma delta eta iota kappa mu nu pi rho tau".split())
    ]
    cleaned = remove_page_furniture(pages)
    assert texts(cleaned[3]) == ["Unique sentence delta"]


def test_heading_at_top_of_a_few_distant_pages_is_kept() -> None:
    pages = [[body(f"Page text {chr(97 + i % 26)}{i}")] for i in range(60)]
    for index in (5, 25, 45):
        pages[index].insert(0, body("Treatment", 0.09))
    assert "Treatment" in texts(remove_page_furniture(pages)[25])


def test_page_labels_use_offset_agreed_by_neighbours() -> None:
    pages = [[body(f"{i + 351} Kidney", 0.96)] for i in range(10)]
    pages[4] = [body("Figure without number")]
    pages[6].append(body("1998 a stray year", 0.05))
    labels = detect_page_labels(pages, [""] * 10)
    assert labels == [str(i + 351) for i in range(10)]


def test_page_labels_are_unknown_without_agreement() -> None:
    pages = [[body(f"{number} mg", 0.05)] for number in (12, 500, 3, 77, 41, 9)]
    assert detect_page_labels(pages, [""] * 6) == [None] * 6


def test_pdf_labels_are_used_only_when_they_match_print() -> None:
    pages = [[body(f"{i + 10}", 0.96)] for i in range(9)] + [[body("online page")]]
    matching = [str(i + 10) for i in range(9)] + ["18.e1"]
    assert detect_page_labels(pages, matching)[-1] == "18.e1"
    assert detect_page_labels(pages, [str(i) for i in range(10)])[0] == "10"


def test_page_number_in_outer_margin_with_unnumbered_pages_between() -> None:
    """Printed pages 1, 2, 3 ... each followed by an online-only page such as `1.e1`."""
    pages, labels = [], []
    for number in range(1, 9):
        number_in_margin = Block((line(str(number), 0.95, 0.95, 0.97),))
        pages += [[body(f"Muscle {number}"), number_in_margin], [body("Online text")]]
        labels += [str(number), f"{number}.e1"]
    assert detect_page_labels(pages, labels) == labels
    assert texts(remove_page_furniture(pages)[0]) == ["Muscle 1"]


def test_numbered_captions_are_not_a_watermark() -> None:
    pages = [[body(f"Figure 7.{number}")] for number in range(20)]
    assert remove_page_furniture(pages) == pages


def test_margin_tab_is_removed() -> None:
    page = [body("Body text"), Block((line("U N I T V", 0.5, 0.94, 0.97),))]
    assert texts(remove_page_furniture([page])[0]) == ["Body text"]


def test_line_end_hyphens() -> None:
    vocabulary = Counter({"dysplasia": 3, "low-dose": 4, "lowdose": 0})
    assert join_lines("abnormal growth (dys-", "plasia) seen", vocabulary) == (
        "abnormal growth (dysplasia) seen"
    )
    assert join_lines("use low-", "dose aspirin", vocabulary) == "use low-dose aspirin"
    known_parts = Counter({"retinol": 9, "binding": 9})
    assert join_lines("a retinol-", "binding protein", known_parts) == "a retinol-binding protein"
    assert join_lines("range 5-", "10 mg", vocabulary) == "range 5- 10 mg"


def test_characters() -> None:
    assert fix_characters("inﬂ ammation of the ﬁnger") == "inflammation of the finger"
    assert fix_characters("Figure 28-\u00ad9") == "Figure 28-9"
    assert fix_characters("immu\u00ad") == "immu-"
    assert fix_characters("Table 75-1 \x07Endocrine") == "Table 75-1 Endocrine"


def test_table_rows_stay_separate() -> None:
    table = Block(
        (
            line("Morphine", 0.30, 0.1, 0.2),
            line("10 mg", 0.30, 0.5, 0.6),
            line("Codeine", 0.33, 0.1, 0.2),
            line("30 mg", 0.33, 0.5, 0.6),
        )
    )
    assert block_text(table, Counter()) == "Morphine | 10 mg\nCodeine | 30 mg"


def test_page_text_separates_blocks() -> None:
    page = [body("Risks"), Block((line("First line", 0.5), line("second line.", 0.53)))]
    assert page_text(page, Counter()) == "Risks\n\nFirst line second line."
