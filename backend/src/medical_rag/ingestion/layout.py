"""Page layout primitives shared by PDF extraction and OCR.

Coordinates are fractions of the page size, so rules work for any page format.
"""

from dataclasses import dataclass

COLUMN_MARGIN = 0.03
SIDE_MARGIN = 0.07
MAX_MARGIN_NOTE_LENGTH = 40


@dataclass(frozen=True)
class Line:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str


@dataclass(frozen=True)
class Block:
    """A paragraph, heading, caption or table fragment."""

    lines: tuple[Line, ...]

    @property
    def x0(self) -> float:
        return min(line.x0 for line in self.lines)

    @property
    def x1(self) -> float:
        return max(line.x1 for line in self.lines)

    @property
    def y0(self) -> float:
        return min(line.y0 for line in self.lines)

    @property
    def is_margin_note(self) -> bool:
        """Short text in the outer edge, such as a chapter tab."""
        in_margin = self.x1 < SIDE_MARGIN or self.x0 > 1 - SIDE_MARGIN
        return in_margin and sum(len(line.text) for line in self.lines) <= MAX_MARGIN_NOTE_LENGTH


def reading_order(blocks: list[Block]) -> list[Block]:
    """Order blocks top to bottom, left column before right column.

    Some PDFs store the right column first. Blocks crossing the middle of the page split it
    into bands; within a band the left column is read before the right one.
    """
    ordered: list[Block] = []
    band: list[Block] = []

    def flush() -> None:
        left = [b for b in band if (b.x0 + b.x1) / 2 < 0.5]
        right = [b for b in band if (b.x0 + b.x1) / 2 >= 0.5]
        ordered.extend(sorted(left, key=lambda b: b.y0))
        ordered.extend(sorted(right, key=lambda b: b.y0))
        band.clear()

    for block in sorted(blocks, key=lambda b: b.y0):
        if block.x0 < 0.5 - COLUMN_MARGIN and block.x1 > 0.5 + COLUMN_MARGIN:
            flush()
            ordered.append(block)
        else:
            band.append(block)
    flush()
    return ordered
