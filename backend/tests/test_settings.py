import pytest
from pydantic import ValidationError

from medical_rag.core.settings import Settings


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Keep the developer's own `.env` and variables out of the tests."""
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def test_defaults_are_valid() -> None:
    assert Settings().app_env == "development"


def test_environment_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "other:1b")
    assert Settings().ollama_model == "other:1b"


def test_unrelated_env_file_entries_are_ignored(tmp_path) -> None:
    (tmp_path / ".env").write_text("GOOGLE_API_KEY=x\nLOG_LEVEL=DEBUG\n", encoding="utf-8")
    assert Settings().log_level == "DEBUG"


def test_overlap_must_be_smaller_than_chunk() -> None:
    with pytest.raises(ValidationError, match="chunk_overlap"):
        Settings(chunk_size=100, chunk_overlap=100)


@pytest.mark.parametrize("secret", ["", "short"])
def test_production_rejects_weak_secret(secret: str) -> None:
    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        Settings(app_env="production", jwt_secret_key=secret)


def test_secret_is_not_shown_in_repr() -> None:
    secret = "a" * 32
    settings = Settings(app_env="production", jwt_secret_key=secret)
    assert secret not in repr(settings)
