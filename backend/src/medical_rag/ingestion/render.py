"""Draw one PDF page as an image: `python -m medical_rag.ingestion.render FILE PAGE`.

A program of its own, because uploaded PDFs are untrusted and drawing them can crash.
"""

import subprocess
import sys
from pathlib import Path

_DPI = 110
_TIMEOUT_SECONDS = 30


class RenderError(RuntimeError):
    """The page could not be drawn."""


def render_page(path: Path, page_number: int) -> bytes:
    """Return the page as PNG. `page_number` starts at 1."""
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "medical_rag.ingestion.render", str(path), str(page_number)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=_TIMEOUT_SECONDS,
            check=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise RenderError(type(error).__name__) from None
    return completed.stdout


def main() -> int:
    import pymupdf

    pymupdf.TOOLS.mupdf_display_errors(False)
    pymupdf.TOOLS.mupdf_display_warnings(False)
    with pymupdf.open(sys.argv[1], filetype="pdf") as pdf:
        image: bytes = pdf[int(sys.argv[2]) - 1].get_pixmap(dpi=_DPI, alpha=False).tobytes("png")
    sys.stdout.buffer.write(image)
    return 0


if __name__ == "__main__":
    sys.exit(main())
