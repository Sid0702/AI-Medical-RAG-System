"""Read page text with positions from a PDF."""

import re
from typing import Any

import pymupdf

from medical_rag.ingestion.layout import Block, Line, reading_order

pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)

_SUPERSCRIPT_FLAG = 1
_EXPONENT = re.compile(r"[-\u2212\u2013+]?\d{1,3}")
_INK_DPI = 36
_INK_CONTRAST = 40  # grey levels a pixel must differ from the page background


def _line_text(spans: list[dict[str, Any]]) -> str:
    """Join spans, writing superscript powers as `10^6` so they do not become `106`."""
    text = ""
    for span in spans:
        part = span["text"]
        is_power = (
            span["flags"] & _SUPERSCRIPT_FLAG
            and text.endswith("10")
            and _EXPONENT.fullmatch(part.strip())
        )
        text += "^" + part.strip() if is_power else part
    return text.strip()


def extract_blocks(page: Any) -> list[Block]:
    """Return the page's text blocks in reading order, without rotated side text."""
    width, height = page.rect.width, page.rect.height
    raw = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]
    horizontal: list[Block] = []
    rotated: list[Block] = []
    for raw_block in raw:
        groups: dict[bool, list[Line]] = {True: [], False: []}
        for raw_line in raw_block.get("lines", []):
            text = _line_text(raw_line["spans"])
            if text:
                x0, y0, x1, y1 = raw_line["bbox"]
                line = Line(x0 / width, y0 / height, x1 / width, y1 / height, text)
                groups[abs(raw_line["dir"][0]) > 0.9].append(line)
        if groups[True]:
            horizontal.append(Block(tuple(groups[True])))
        if groups[False]:
            rotated.append(Block(tuple(groups[False])))

    def size(blocks: list[Block]) -> int:
        return sum(len(line.text) for block in blocks for line in block.lines)

    # A landscape table printed sideways is content; its stored order is already right.
    if size(rotated) > size(horizontal):
        return rotated
    return reading_order(horizontal)


def ink_coverage(page: Any) -> float:
    """Share of pixels that stand out from the background.

    Measured against the page's own background, because pale scans have no truly dark pixels.
    """
    pixels: bytes = page.get_pixmap(dpi=_INK_DPI, colorspace=pymupdf.csGRAY, alpha=False).samples
    background = sorted(pixels)[len(pixels) // 2]
    marked = sum(abs(value - background) > _INK_CONTRAST for value in pixels)
    return marked / len(pixels)


def render_png(page: Any, dpi: int) -> bytes:
    data: bytes = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False).tobytes("png")
    return data
