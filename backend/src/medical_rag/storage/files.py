"""Where document files live."""

from pathlib import Path

from medical_rag.core.settings import Settings
from medical_rag.storage.models import Document


def uploads_folder(settings: Settings) -> Path:
    return settings.data_dir / "uploads"


def document_path(document: Document, settings: Settings) -> Path:
    """Library books stay in the user's own folder; uploads have generated names."""
    folder = settings.pdf_dir if document.visibility == "library" else uploads_folder(settings)
    return folder / document.storage_key
