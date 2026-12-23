"""One JSON object per log line. Never pass questions, answers or document text to a logger."""

import json
import logging
import traceback
from datetime import UTC, datetime
from pathlib import Path

_FIELDS = (
    "request_id method route status duration_ms document_id error_code stage outcome model_calls"
    " dropped"
).split()


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, object] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        entry.update({name: getattr(record, name) for name in _FIELDS if hasattr(record, name)})
        if record.exc_info and record.exc_info[0]:
            # An exception's own text can quote its input, so only its type and place are kept.
            entry["exception"] = record.exc_info[0].__name__
            entry["at"] = [
                f"{Path(frame.filename).name}:{frame.lineno} {frame.name}"
                for frame in traceback.extract_tb(record.exc_info[2])[-6:]
            ]
        return json.dumps(entry, ensure_ascii=False)


def configure_logging(level: str) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)
    for name in ("httpx", "httpx2", "sentence_transformers"):
        logging.getLogger(name).setLevel("WARNING")
