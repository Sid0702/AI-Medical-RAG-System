"""Tesseract OCR with an on-disk cache, so an interrupted run does not start again."""

import csv
import io
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from medical_rag.ingestion.layout import Block, Line

_TIMEOUT_SECONDS = 180


class OcrError(RuntimeError):
    """OCR could not run."""


@dataclass(frozen=True)
class OcrResult:
    blocks: list[Block]
    confidence: float  # mean word confidence, 0 to 100


def parse_tsv(tsv: str) -> OcrResult:
    rows = list(csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE))
    page = next((row for row in rows if row["level"] == "1"), None)
    if page is None:
        return OcrResult([], 0)
    width, height = int(page["width"]), int(page["height"])

    paragraphs: dict[tuple[str, str], dict[str, list[dict[str, str]]]] = {}
    confidences: list[float] = []
    for row in rows:
        if row["level"] != "5" or not (row["text"] or "").strip():
            continue
        confidences.append(float(row["conf"]))
        lines = paragraphs.setdefault((row["block_num"], row["par_num"]), {})
        lines.setdefault(row["line_num"], []).append(row)

    blocks = []
    for lines in paragraphs.values():
        block_lines = []
        for words in lines.values():
            boxes = [[int(w[key]) for key in ("left", "top", "width", "height")] for w in words]
            block_lines.append(
                Line(
                    min(b[0] for b in boxes) / width,
                    min(b[1] for b in boxes) / height,
                    max(b[0] + b[2] for b in boxes) / width,
                    max(b[1] + b[3] for b in boxes) / height,
                    " ".join(w["text"].strip() for w in words),
                )
            )
        blocks.append(Block(tuple(block_lines)))
    confidence = sum(confidences) / len(confidences) if confidences else 0
    return OcrResult(blocks, confidence)


def run_tesseract(png: bytes, command: str, dpi: int) -> OcrResult:
    try:
        completed = subprocess.run(
            [command, "stdin", "stdout", "-l", "eng", "--dpi", str(dpi), "tsv"],
            input=png,
            capture_output=True,
            timeout=_TIMEOUT_SECONDS,
            check=True,
            # Pages already run in parallel; one thread each keeps the machine responsive.
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        )
    except FileNotFoundError as error:
        raise OcrError(f"Tesseract not found at '{command}'. Set TESSERACT_CMD.") from error
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise OcrError(f"Tesseract failed: {type(error).__name__}") from error
    return parse_tsv(completed.stdout.decode("utf-8", errors="replace"))


class OcrCache:
    def __init__(self, root: Path, document_sha256: str, dpi: int) -> None:
        self._folder = root / document_sha256 / f"dpi{dpi}"

    def load(self, page_number: int) -> OcrResult | None:
        path = self._folder / f"{page_number}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        blocks = [Block(tuple(Line(*line) for line in block)) for block in data["blocks"]]
        return OcrResult(blocks, data["confidence"])

    def save(self, page_number: int, result: OcrResult) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        blocks = [[[n.x0, n.y0, n.x1, n.y1, n.text] for n in b.lines] for b in result.blocks]
        temporary = self._folder / f"{page_number}.tmp"
        temporary.write_text(
            json.dumps({"confidence": result.confidence, "blocks": blocks}, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary.replace(self._folder / f"{page_number}.json")
