"""Validated application settings, read from environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

MIN_JWT_SECRET_LENGTH = 32


class Settings(BaseSettings):
    # `.env` also holds values for Compose and the old Streamlit app, so ignore extras.
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    data_dir: Path = Path("data")
    pdf_dir: Path = Path("medical_pdfs")
    database_url: str = "sqlite:///data/app.db"

    max_upload_mb: int = Field(default=250, ge=1, le=2000)
    ingestion_timeout_minutes: int = Field(default=240, ge=1)
    # Reachable from this computer only. A container needs 0.0.0.0 and its service name.
    api_host: str = "127.0.0.1"
    allowed_hosts: list[str] = ["localhost", "127.0.0.1"]
    api_port: int = Field(default=8000, ge=1, le=65535)

    tesseract_cmd: str = "tesseract"
    ocr_dpi: int = Field(default=300, ge=150, le=600)
    ocr_workers: int = Field(default=3, ge=1, le=16)
    ocr_min_confidence: float = Field(default=60, ge=0, le=100)

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"  # empty turns reranking off
    answer_passages: int = Field(default=3, ge=1, le=5)
    ollama_base_url: str = "http://127.0.0.1:11434"  # "localhost" adds 2 s on Windows
    ollama_model: str = "qwen3:4b"
    ollama_timeout_seconds: float = Field(default=300, gt=0)

    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)

    jwt_secret_key: SecretStr = SecretStr("")
    access_token_minutes: int = Field(default=30, ge=5, le=120)
    session_hours: int = Field(default=12, ge=1, le=168)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if (
            self.app_env == "production"
            and len(self.jwt_secret_key.get_secret_value()) < MIN_JWT_SECRET_LENGTH
        ):
            raise ValueError(
                f"JWT_SECRET_KEY needs at least {MIN_JWT_SECRET_LENGTH} characters in production"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
