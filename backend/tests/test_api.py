import json
import logging
import re
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pymupdf
import pytest

pytest.importorskip("faiss")

from alembic import command
from fastapi.testclient import TestClient
from sqlalchemy import select
from test_ingestion_pipeline import alembic_config

from medical_rag.accounts.service import AccountService
from medical_rag.api.app import create_app
from medical_rag.api.services import Parts
from medical_rag.core.errors import AppError
from medical_rag.core.logs import JsonFormatter
from medical_rag.core.settings import Settings
from medical_rag.documents.service import clean_filename
from medical_rag.generation.ollama import LanguageModelError
from medical_rag.ingestion.pipeline import IngestionError, ingest_pdf
from medical_rag.storage.database import create_database_engine, create_session_factory
from medical_rag.storage.files import document_path
from medical_rag.storage.models import Chunk, Document, IngestionJob, Message

FACT = "Digoxin is a cardiac glycoside obtained from the foxglove plant. "
QUESTION = "What is digoxin?"
PASSWORD = "correct horse battery"


class HashEmbedder:
    """Counts words into fixed buckets."""

    model_name = "test/hash"

    def __init__(self) -> None:
        self.embedded: list[str] = []

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        self.embedded += texts
        raw = np.full((len(texts), 64), 0.001, dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                raw[row, sum(map(ord, word)) % 64] += 1
        return raw / np.linalg.norm(raw, axis=1, keepdims=True)


class FakeModel:
    def __init__(self) -> None:
        self.ready = True
        self.fail = False
        self.before_reply = lambda: None

    def is_ready(self) -> bool:
        return self.ready

    def complete_json(self, messages: Sequence, schema: dict) -> str:
        self.before_reply()
        if self.fail:
            raise LanguageModelError("down")
        statement = {"text": "Digoxin is a cardiac glycoside.", "sources": [1]}
        return json.dumps({"status": "answered", "statements": [statement]})


class Api:
    """The application with its slow parts replaced; ingestion itself is real."""

    def __init__(self, folder: Path) -> None:
        self.settings = Settings(
            _env_file=None,
            data_dir=folder / "data",
            pdf_dir=folder / "books",
            database_url=f"sqlite:///{(folder / 'data/app.db').as_posix()}",
            max_upload_mb=1,
        )
        self.settings.pdf_dir.mkdir()
        command.upgrade(alembic_config(self.settings.database_url), "head")
        self.sessions = create_session_factory(create_database_engine(self.settings.database_url))
        accounts = AccountService(self.settings, self.sessions)
        for name, role in (("ann", "user"), ("bob", "user"), ("root", "admin")):
            accounts.create(None, f"{name}@example.org", name, PASSWORD, role)
        self.embedder = HashEmbedder()
        self.model = FakeModel()
        self.gate = threading.Event()
        self.gate.set()

    def ingest(self, document_id: str) -> None:
        self.gate.wait(10)
        with self.sessions() as session:
            path = document_path(session.get_one(Document, document_id), self.settings)
        try:
            ingest_pdf(path, self.settings, self.sessions, document_id=document_id)
        except IngestionError:
            pass  # as in the real program, the reason is stored with the job

    def client(self) -> TestClient:
        parts = Parts(self.embedder, None, self.model, self.ingest, self.gate.set)
        app = create_app(self.settings, lambda settings: parts)
        return TestClient(app, base_url="http://localhost", raise_server_exceptions=False)


@pytest.fixture
def api(tmp_path) -> Api:
    return Api(tmp_path)


def sign_in(client: TestClient, name: str, password: str = PASSWORD) -> TestClient:
    """Return a separate browser on the same running API."""
    browser = TestClient(client.app, base_url="http://localhost", raise_server_exceptions=False)
    login = {"email": f"{name}@example.org", "password": password}
    response = browser.post("/api/v1/auth/login", json=login)
    assert response.status_code == 200, response.text
    browser.headers["X-CSRF-Token"] = response.json()["csrf_token"]
    return browser


@pytest.fixture
def visitor(api) -> Iterator[TestClient]:
    """The running API, not signed in."""
    with api.client() as client:
        yield client


@pytest.fixture
def client(visitor) -> TestClient:
    return sign_in(visitor, "ann")


def pdf(text: str = FACT) -> bytes:
    document = pymupdf.open()
    for number in range(1, 3):
        page = document.new_page()
        for row in range(6):
            page.insert_text(
                (72, 120 + 20 * row), f"{text}Line {row} of page {number}.", fontsize=8
            )
    return document.tobytes()


def upload(client: TestClient, content: bytes, name: str = "My%20notes.pdf", **headers: str):
    headers = {"Content-Type": "application/pdf", "X-Filename": name, **headers}
    return client.post("/api/v1/documents", content=content, headers=headers)


def finished(client: TestClient, document_id: str) -> dict:
    client.app.state.services.worker._pool.submit(lambda: None).result(20)
    return client.get(f"/api/v1/documents/{document_id}").json()


def files(api: Api) -> list[str]:
    return sorted(path.name for path in (api.settings.data_dir / "uploads").iterdir())


def test_upload_index_ask_cite_and_delete(api, client) -> None:
    before = client.post("/api/v1/chat", json={"question": QUESTION}).json()
    assert before["message"]["status"] == "insufficient_evidence"

    response = upload(client, pdf())
    assert response.status_code == 202
    document = finished(client, response.json()["id"])
    assert (document["status"], document["title"], document["page_count"]) == (
        "indexed",
        "My notes",
        2,
    )
    assert files(api) == [f"{document['id']}.pdf"]  # generated name, no leftovers

    chat = client.post("/api/v1/chat", json={"question": QUESTION}).json()
    message = chat["message"]
    assert message["status"] == "answered"
    assert message["statements"] == [{"text": "Digoxin is a cardiac glycoside.", "sources": [1]}]
    citation = message["citations"][0]
    assert citation["document_id"] == document["id"] and citation["page_start"] in (1, 2)
    assert "foxglove" in citation["passage"]

    assert client.delete(f"/api/v1/documents/{document['id']}").status_code == 204
    assert files(api) == []
    with api.sessions() as session:
        assert session.scalars(select(Chunk)).all() == []
    # The old answer keeps its page reference but no text of the deleted document.
    saved = client.get(f"/api/v1/conversations/{chat['conversation_id']}").json()
    assert saved["messages"][1]["citations"][0]["passage"] is None
    after = client.post("/api/v1/chat", json={"question": QUESTION}).json()
    assert after["message"]["status"] == "insufficient_evidence"


def test_second_document_is_added_without_embedding_the_first_again(api, client) -> None:
    first = finished(client, upload(client, pdf()).json()["id"])
    api.embedder.embedded.clear()
    second = finished(client, upload(client, pdf("Aspirin inhibits platelets. ")).json()["id"])
    assert (first["status"], second["status"]) == ("indexed", "indexed")
    assert api.embedder.embedded and all("Aspirin" in text for text in api.embedder.embedded)
    chat = client.post("/api/v1/chat", json={"question": QUESTION}).json()
    assert chat["message"]["citations"][0]["document_id"] == first["id"]


def test_same_file_is_stored_once(api, client) -> None:
    content = pdf()
    first = upload(client, content).json()
    finished(client, first["id"])
    again = upload(client, content, "other.pdf")
    assert (again.status_code, again.json()["id"]) == (200, first["id"])
    assert len(files(api)) == 1


@pytest.mark.parametrize(
    ("content", "headers", "status", "code"),
    [
        (b"MZ" + b"x" * 5000, {}, 415, "not_a_pdf"),
        (b"", {}, 415, "not_a_pdf"),
        (b"%PDF-" + b"x" * (1024 * 1024 + 1), {}, 413, "file_too_large"),
        (b"%PDF-1.7", {"Content-Type": "text/plain"}, 415, "not_a_pdf"),
        (b"%PDF-1.7", {"X-Filename": ".pdf"}, 422, "invalid_filename"),
    ],
    ids=["program", "empty", "too large", "other type", "no name"],
)
def test_bad_uploads_are_refused_and_leave_nothing(
    api, client, content, headers, status, code
) -> None:
    response = client.post(
        "/api/v1/documents",
        content=content,
        headers={"Content-Type": "application/pdf", "X-Filename": "a.pdf", **headers},
    )
    assert (response.status_code, response.json()["error"]["code"]) == (status, code)
    assert client.get("/api/v1/documents").json() == []
    folder = api.settings.data_dir / "uploads"
    assert not folder.exists() or files(api) == []


def test_unreadable_pdf_fails_with_a_reason_and_can_be_sent_again(client) -> None:
    broken = b"%PDF-1.7 this is not really a document"
    document = finished(client, upload(client, broken).json()["id"])
    assert (document["status"], document["error_code"]) == ("failed", "invalid_pdf")
    assert upload(client, broken).json()["status"] in ("queued", "failed")
    finished(client, document["id"])
    assert client.delete(f"/api/v1/documents/{document['id']}").status_code == 204


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("../../etc/passwd", "passwd.pdf"),
        ("C:\\Users\\me\\Heart notes.PDF", "Heart notes.pdf"),
        ("a\x00b\n.pdf", "ab.pdf"),
        ("x" * 500 + ".pdf", "x" * 150 + ".pdf"),
    ],
)
def test_filenames_are_cleaned(raw, clean) -> None:
    assert clean_filename(raw) == clean


def test_empty_filename_is_refused() -> None:
    with pytest.raises(AppError):
        clean_filename("../..")


def test_document_cannot_be_deleted_while_processing(api, client) -> None:
    api.gate.clear()
    document_id = upload(client, pdf()).json()["id"]
    assert client.delete(f"/api/v1/documents/{document_id}").status_code == 409
    api.gate.set()
    assert finished(client, document_id)["status"] == "indexed"


def test_library_books_are_protected(api, client) -> None:
    path = api.settings.pdf_dir / "Book.pdf"
    path.write_bytes(pdf())
    ingest_pdf(path, api.settings, api.sessions)
    book = client.get("/api/v1/documents").json()[0]
    assert book["visibility"] == "library"
    assert client.delete(f"/api/v1/documents/{book['id']}").status_code == 403
    assert path.exists()


def test_interrupted_upload_continues_after_a_restart(api) -> None:
    with api.client() as visitor:
        client = sign_in(visitor, "ann")
        document_id = upload(client, pdf()).json()["id"]
        finished(client, document_id)
    with api.sessions() as session:
        session.get_one(Document, document_id).status = "processing"
        session.commit()
    (api.settings.data_dir / "uploads" / "stale.part").write_bytes(b"x")
    with api.client() as visitor:
        client = sign_in(visitor, "ann")
        assert finished(client, document_id)["status"] == "indexed"
        assert files(api) == [f"{document_id}.pdf"]
        answer = client.post("/api/v1/chat", json={"question": QUESTION}).json()
        assert answer["message"]["status"] == "answered"


def test_crash_while_processing_is_reported(api, client) -> None:
    def crash(document_id: str) -> None:
        with api.sessions() as session:
            session.get_one(Document, document_id).status = "processing"
            session.add(IngestionJob(document_id=document_id))
            session.commit()

    client.app.state.services.worker._ingest = crash
    document = finished(client, upload(client, pdf()).json()["id"])
    assert (document["status"], document["error_code"]) == ("failed", "processing_stopped")
    with api.sessions() as session:
        assert [job.status for job in session.scalars(select(IngestionJob))] == ["failed"]


def test_conversation_is_kept_listed_and_deleted(api, client) -> None:
    finished(client, upload(client, pdf()).json()["id"])
    first = client.post("/api/v1/chat", json={"question": QUESTION}).json()
    conversation_id = first["conversation_id"]
    body = {"question": "Should I take digoxin?", "conversation_id": conversation_id}
    second = client.post("/api/v1/chat", json=body).json()
    assert second["message"]["status"] == "personal_advice"

    assert [c["title"] for c in client.get("/api/v1/conversations").json()] == [QUESTION]
    detail = client.get(f"/api/v1/conversations/{conversation_id}").json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"] * 2
    assert detail["messages"][1] == first["message"]
    assert detail["created_at"].endswith("Z")

    assert client.delete(f"/api/v1/conversations/{conversation_id}").status_code == 204
    assert client.get(f"/api/v1/conversations/{conversation_id}").status_code == 404
    with api.sessions() as session:
        assert session.scalars(select(Message)).all() == []
    assert client.post("/api/v1/chat", json=body).status_code == 404


def test_model_failure_is_a_normal_reply(api, client) -> None:
    finished(client, upload(client, pdf()).json()["id"])
    api.model.fail = True
    message = client.post("/api/v1/chat", json={"question": QUESTION}).json()["message"]
    assert (message["status"], message["error_code"]) == ("failed", "model_unavailable")


def events(text: str) -> list[tuple[str, dict]]:
    pairs = (block.split("\ndata: ", 1) for block in text.strip().split("\n\n"))
    return [(name.removeprefix("event: "), json.loads(data)) for name, data in pairs]


def test_stream_reports_progress_then_the_checked_answer(api, client) -> None:
    finished(client, upload(client, pdf()).json()["id"])
    response = client.post("/api/v1/chat/stream", json={"question": QUESTION})
    assert response.headers["content-type"].startswith("text/event-stream")
    received = events(response.text)
    assert [name for name, _ in received] == ["stage", "stage", "answer"]
    assert [data["stage"] for _, data in received[:2]] == ["searching", "writing"]
    assert received[-1][1]["message"]["status"] == "answered"


def test_stream_errors_are_safe(api, client) -> None:
    finished(client, upload(client, pdf()).json()["id"])

    def explode() -> None:
        raise RuntimeError("secret detail")

    api.model.before_reply = explode
    response = client.post("/api/v1/chat/stream", json={"question": QUESTION})
    name, data = events(response.text)[-1]
    assert (name, data["error"]["code"]) == ("error", "internal_error")
    assert "secret" not in response.text
    missing = {"question": QUESTION, "conversation_id": "none"}
    assert client.post("/api/v1/chat/stream", json=missing).status_code == 404


def test_health_and_readiness(api, client) -> None:
    assert client.get("/api/v1/health").json() == {"status": "ok"}
    assert client.get("/api/v1/ready").status_code == 200
    api.model.ready = False
    response = client.get("/api/v1/ready")
    assert response.status_code == 503
    assert response.json() == {"ready": False, "database": True, "language_model": False}


@pytest.mark.parametrize(
    "headers", [{"Origin": "https://evil.example"}, {"Host": "evil.example"}, {"Origin": "null"}]
)
def test_other_websites_cannot_use_the_api(client, headers) -> None:
    response = client.get("/api/v1/conversations", headers=headers)
    assert (response.status_code, response.json()["error"]["code"]) == (403, "foreign_origin")


def test_local_pages_can_use_the_api(client) -> None:
    headers = {"Origin": "http://localhost:3000"}
    assert client.get("/api/v1/conversations", headers=headers).status_code == 200


def test_errors_and_logs_never_repeat_the_question(api, client) -> None:
    lines: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if not record.name.startswith("httpx"):  # the test client itself
                lines.append(JsonFormatter().format(record))

    handler = Capture()
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel("INFO")
    secret = "zebrafish"
    try:
        finished(client, upload(client, pdf()).json()["id"])
        invalid = client.post("/api/v1/chat", json={"question": secret * 200})
        assert invalid.status_code == 422 and "question" in invalid.json()["error"]["message"]
        client.post("/api/v1/chat", json={"question": f"What is {secret}?"})
        client.get(f"/api/v1/{secret}")

        def explode() -> None:
            raise RuntimeError(secret)

        api.model.before_reply = explode
        failed = client.post("/api/v1/chat", json={"question": QUESTION})
        assert failed.status_code == 500
    finally:
        root.removeHandler(handler)
    assert secret not in invalid.text + failed.text + "".join(lines)
    request_id = failed.json()["error"]["request_id"]
    assert request_id == failed.headers["X-Request-ID"]
    entries = [json.loads(line) for line in lines]
    error = next(entry for entry in entries if entry.get("exception"))
    assert (error["exception"], error["request_id"]) == ("RuntimeError", request_id)
    assert {e["route"] for e in entries if "route" in e} >= {"/api/v1/chat", "unmatched"}


def test_old_database_is_refused_with_instructions(tmp_path) -> None:
    api = Api(tmp_path)
    command.downgrade(alembic_config(api.settings.database_url), "0001")
    with pytest.raises(RuntimeError, match="alembic upgrade head"), api.client():
        pass


def test_cited_page_is_shown_as_an_image(client) -> None:
    document_id = finished(client, upload(client, pdf()).json()["id"])["id"]
    page = client.get(f"/api/v1/documents/{document_id}/pages/2")
    assert (page.status_code, page.headers["content-type"]) == (200, "image/png")
    assert page.content.startswith(b"\x89PNG") and page.headers["cache-control"] == "no-store"
    for number in ("0", "3", "-1"):
        assert client.get(f"/api/v1/documents/{document_id}/pages/{number}").status_code == 404
    assert client.get(f"/api/v1/documents/{document_id}/pages/x").status_code == 422


def test_page_of_a_damaged_file_is_a_clean_error(api, client) -> None:
    document_id = finished(client, upload(client, pdf()).json()["id"])["id"]
    (api.settings.data_dir / "uploads" / f"{document_id}.pdf").write_bytes(b"%PDF-broken")
    response = client.get(f"/api/v1/documents/{document_id}/pages/1")
    assert (response.status_code, response.json()["error"]["code"]) == (422, "page_not_drawable")
