"""Who can do what: sign-in, roles and separation between users."""

import json
from datetime import timedelta

import jwt
import pytest

pytest.importorskip("faiss")

from fastapi.routing import APIRoute
from sqlalchemy import select
from test_api import PASSWORD, QUESTION, Api, api, client, finished, pdf, sign_in, upload, visitor

from medical_rag.accounts.service import AccountService, AttemptLimit
from medical_rag.accounts.tokens import TokenSigner
from medical_rag.api.security import COOKIE
from medical_rag.core.errors import AppError
from medical_rag.core.settings import Settings
from medical_rag.ingestion.pipeline import ingest_pdf
from medical_rag.storage.models import (
    AuditEvent,
    AuthSession,
    Conversation,
    Document,
    User,
    utc_now,
)

__all__ = ["api", "client", "visitor"]  # fixtures

PUBLIC = {
    ("GET", "/api/v1/health"),
    ("GET", "/api/v1/ready"),
    ("POST", "/api/v1/auth/login"),
}
LOGIN = "/api/v1/auth/login"
ME = "/api/v1/auth/me"


@pytest.fixture
def bob(visitor):
    return sign_in(visitor, "bob")


@pytest.fixture
def root(visitor):
    return sign_in(visitor, "root")


def api_routes(app) -> list[tuple[str, str]]:
    paths = app.openapi()["paths"]
    return [(method.upper(), path) for path, methods in paths.items() for method in methods]


def test_every_other_route_needs_a_sign_in(visitor) -> None:
    routes = api_routes(visitor.app)
    assert set(routes) >= PUBLIC and len(routes) > 12
    for method, path in routes:
        if (method, path) not in PUBLIC:
            response = visitor.request(method, path.replace("{", "").replace("}", ""))
            assert (response.status_code, response.json()["error"]["code"]) == (
                401,
                "not_signed_in",
            ), (method, path)


def test_every_changing_route_needs_the_csrf_token(visitor, root) -> None:
    del root.headers["X-CSRF-Token"]
    for method, path in api_routes(visitor.app):
        if method != "GET" and (method, path) not in PUBLIC:
            response = root.request(method, path)
            assert response.json()["error"]["code"] == "csrf_failed", (method, path)


# Separation between users


def test_documents_of_others_are_invisible(api, client, bob, root) -> None:
    document_id = upload(client, pdf()).json()["id"]
    assert finished(client, document_id)["status"] == "indexed"
    for stranger in (bob, root):  # administrators get no exception
        assert stranger.get("/api/v1/documents").json() == []
        assert stranger.get(f"/api/v1/documents/{document_id}").status_code == 404
        assert stranger.delete(f"/api/v1/documents/{document_id}").status_code == 404
        assert stranger.get(f"/api/v1/documents/{document_id}/pages/1").status_code == 404
        message = stranger.post("/api/v1/chat", json={"question": QUESTION}).json()["message"]
        assert message["status"] == "insufficient_evidence" and message["citations"] == []
        # The words exist in Ann's file, but saying so would give it away.
        assert "digoxin" in message["content"]
    assert client.get(f"/api/v1/documents/{document_id}").json()["status"] == "indexed"


def test_search_uses_own_and_library_documents_only(api, client, bob) -> None:
    anns = finished(client, upload(client, pdf()).json()["id"])["id"]
    bobs = finished(bob, upload(bob, pdf("Digoxin slows the heart rate. ")).json()["id"])["id"]
    for person, own in ((client, anns), (bob, bobs)):
        message = person.post("/api/v1/chat", json={"question": QUESTION}).json()["message"]
        assert {c["document_id"] for c in message["citations"]} == {own}


def test_library_books_are_shared(api, visitor) -> None:
    path = api.settings.pdf_dir / "Book.pdf"
    content = pdf()
    path.write_bytes(content)
    ingest_pdf(path, api.settings, api.sessions)
    with api.sessions() as session:
        book = session.scalars(select(Document)).one()
        book.status = "indexed"
        session.commit()
    visitor.app.state.services.documents._library.refresh()
    for name in ("ann", "bob"):
        person = sign_in(visitor, name)
        message = person.post("/api/v1/chat", json={"question": QUESTION}).json()["message"]
        assert message["citations"][0]["document_id"] == book.id
        # Uploading the same file again points to the book.
        assert upload(person, content).json()["id"] == book.id


def test_same_file_from_two_people_stays_separate(api, client, bob) -> None:
    content = pdf()
    first = upload(client, content)
    finished(client, first.json()["id"])
    second = upload(bob, content)
    # 202 as for any new file: Bob cannot tell that Ann has it.
    assert (second.status_code, second.json()["id"] != first.json()["id"]) == (202, True)
    finished(bob, second.json()["id"])
    ocr = api.settings.data_dir / "ocr"
    with api.sessions() as session:
        sha256 = session.get_one(Document, first.json()["id"]).sha256
    (ocr / sha256).mkdir(parents=True)

    assert client.delete(f"/api/v1/documents/{first.json()['id']}").status_code == 204
    assert (ocr / sha256).exists()  # still used by Bob's copy
    answer = bob.post("/api/v1/chat", json={"question": QUESTION}).json()["message"]
    assert answer["citations"][0]["document_id"] == second.json()["id"]
    assert bob.delete(f"/api/v1/documents/{second.json()['id']}").status_code == 204
    assert not (ocr / sha256).exists()


def test_conversations_of_others_are_invisible(client, bob, root) -> None:
    chat = client.post("/api/v1/chat", json={"question": QUESTION}).json()
    conversation_id = chat["conversation_id"]
    body = {"question": QUESTION, "conversation_id": conversation_id}
    for stranger in (bob, root):
        assert stranger.get("/api/v1/conversations").json() == []
        assert stranger.get(f"/api/v1/conversations/{conversation_id}").status_code == 404
        assert stranger.delete(f"/api/v1/conversations/{conversation_id}").status_code == 404
        assert stranger.post("/api/v1/chat", json=body).status_code == 404
        assert stranger.post("/api/v1/chat/stream", json=body).status_code == 404
    assert len(client.get(f"/api/v1/conversations/{conversation_id}").json()["messages"]) == 2


def test_old_citation_loses_its_text_when_access_ends(api, client) -> None:
    document_id = finished(client, upload(client, pdf()).json()["id"])["id"]
    chat = client.post("/api/v1/chat", json={"question": QUESTION}).json()
    assert chat["message"]["citations"][0]["passage"]
    with api.sessions() as session:
        bob_id = session.scalar(select(User.id).where(User.email == "bob@example.org"))
        session.get_one(Document, document_id).owner_id = bob_id
        session.commit()
    saved = client.get(f"/api/v1/conversations/{chat['conversation_id']}").json()
    assert saved["messages"][1]["citations"][0]["passage"] is None


# Signing in and out


def test_cookie_is_protected_and_holds_no_secret(api, visitor) -> None:
    login = {"email": " ANN@example.org ", "password": PASSWORD}
    response = visitor.post(LOGIN, json=login)
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and "path=/api" in cookie
    assert "password" not in json.dumps(response.json()["user"])
    with api.sessions() as session:
        hashed = session.scalar(select(User.password_hash).where(User.email == "ann@example.org"))
    assert hashed.startswith("$argon2id$") and PASSWORD not in hashed


@pytest.mark.parametrize("email", ["ann@example.org", "nobody@example.org"])
def test_wrong_sign_in_gives_one_answer_for_all_reasons(visitor, email) -> None:
    response = visitor.post(LOGIN, json={"email": email, "password": "wrong password!"})
    assert (response.status_code, response.json()["error"]["code"]) == (401, "wrong_credentials")


def test_guessing_is_slowed_down(visitor) -> None:
    guess = {"email": "ann@example.org", "password": "wrong password!"}
    assert [visitor.post(LOGIN, json=guess).status_code for _ in range(6)] == [401] * 5 + [429]
    right = {"email": "ann@example.org", "password": PASSWORD}
    assert visitor.post(LOGIN, json=right).status_code == 429
    sign_in(visitor, "bob")  # others are not affected


def test_attempts_are_forgotten_after_the_window() -> None:
    now = [0.0]
    limit = AttemptLimit(lambda: now[0])
    for _ in range(5):
        limit.failed("a")
    with pytest.raises(AppError):
        limit.check("a")
    now[0] = 15 * 60 + 1
    limit.check("a")


def test_sign_out_ends_the_token_itself(client, visitor) -> None:
    stolen = client.cookies.get(COOKIE)
    assert client.post("/api/v1/auth/logout").status_code == 204
    assert COOKIE not in client.cookies
    visitor.cookies.set(COOKIE, stolen, domain="localhost.local", path="/api")
    assert visitor.get(ME).status_code == 401


def with_token(visitor, token: str) -> int:
    return visitor.get(ME, headers={"Cookie": f"{COOKIE}={token}"}).status_code


def test_forged_and_expired_tokens_are_refused(api, client, visitor) -> None:
    good = client.cookies.get(COOKIE)
    assert with_token(visitor, good) == 200
    claims = jwt.decode(good, options={"verify_signature": False})
    assert with_token(visitor, jwt.encode(claims, "x" * 40, algorithm="HS256")) == 401
    assert with_token(visitor, jwt.encode(claims, None, algorithm="none")) == 401
    assert with_token(visitor, "nonsense") == 401

    with api.sessions() as session:
        session.scalars(select(AuthSession)).one().expires_at = utc_now() - timedelta(seconds=1)
        session.commit()
    assert with_token(visitor, good) == 401


def test_token_is_renewed_while_in_use(api, client, visitor) -> None:
    signer = visitor.app.state.services.accounts._tokens
    claims = signer.read(client.cookies.get(COOKIE))
    lifetime, signer._lifetime = signer._lifetime, timedelta(minutes=10)
    old = signer.sign(claims.user_id, claims.session_id, claims.csrf)
    signer._lifetime = lifetime
    response = visitor.get(ME, headers={"Cookie": f"{COOKIE}={old}"})
    assert COOKIE in response.headers["set-cookie"]
    assert response.json()["csrf_token"] == claims.csrf  # open pages keep working
    assert "set-cookie" not in client.get(ME).headers


def test_password_change_ends_other_sign_ins(visitor, client) -> None:
    other = sign_in(visitor, "ann")
    change = {"current_password": "wrong password!", "new_password": "another long password"}
    assert client.post("/api/v1/auth/password", json=change).status_code == 403
    change["current_password"] = PASSWORD
    assert client.post("/api/v1/auth/password", json={**change, "new_password": "short"}).json()[
        "error"
    ]["code"] == ("weak_password")
    assert client.post("/api/v1/auth/password", json=change).status_code == 204
    assert client.get(ME).status_code == 200
    assert other.get(ME).status_code == 401
    sign_in(visitor, "ann", "another long password")


# Administration


def test_only_administrators_manage_accounts(client, root) -> None:
    new = {"email": "carl@example.org", "password": PASSWORD}
    assert client.get("/api/v1/users").status_code == 403
    assert client.post("/api/v1/users", json=new).status_code == 403
    assert client.patch("/api/v1/users/x", json={"role": "admin"}).status_code == 403
    created = root.post("/api/v1/users", json=new)
    assert (created.status_code, created.json()["role"]) == (201, "user")
    assert root.post("/api/v1/users", json=new).status_code == 409
    assert len(root.get("/api/v1/users").json()) == 4


@pytest.mark.parametrize("change", [{"is_active": False}, {"password": "a new long password"}])
def test_account_changes_end_sign_ins_at_once(visitor, client, root, change) -> None:
    user_id = client.get(ME).json()["user"]["id"]
    assert root.patch(f"/api/v1/users/{user_id}", json=change).status_code == 200
    assert client.get(ME).status_code == 401
    login = {"email": "ann@example.org", "password": PASSWORD}
    assert visitor.post(LOGIN, json=login).status_code == 401


def test_disabled_account_is_refused_even_with_an_open_session(api, client) -> None:
    with api.sessions() as session:
        user = session.scalar(select(User).where(User.email == "ann@example.org"))
        user.is_active = False
        session.commit()
    assert client.get(ME).status_code == 401


def test_last_administrator_cannot_be_removed(root) -> None:
    user_id = root.get(ME).json()["user"]["id"]
    for change in ({"is_active": False}, {"role": "user"}):
        response = root.patch(f"/api/v1/users/{user_id}", json=change)
        assert response.json()["error"]["code"] == "last_admin"
    assert root.get(ME).status_code == 200


def test_actions_are_audited_without_personal_data(api, client, root) -> None:
    document_id = finished(client, upload(client, pdf(), "Private.pdf").json()["id"])["id"]
    client.delete(f"/api/v1/documents/{document_id}")
    client.post(LOGIN, json={"email": "ann@example.org", "password": "wrong password!"})
    root.post("/api/v1/users", json={"email": "carl@example.org", "password": PASSWORD})
    with api.sessions() as session:
        events = session.scalars(select(AuditEvent).order_by(AuditEvent.created_at)).all()
    recent = [(e.action, e.outcome) for e in events if e.request_id]
    assert recent == [
        ("auth.login", "success"),
        ("auth.login", "success"),
        ("document.upload", "success"),
        ("document.delete", "success"),
        ("auth.login", "denied"),
        ("user.create", "success"),
    ]
    text = " ".join(str(vars(event)) for event in events)
    assert "@" not in text and "Private" not in text


def test_first_account_takes_over_older_data(tmp_path) -> None:
    api = Api(tmp_path)
    with api.sessions() as session:
        for user in session.scalars(select(User)):
            session.delete(user)
        session.query(AuditEvent).delete()
        session.add(Conversation(title="old"))
        session.commit()
    accounts = AccountService(api.settings, api.sessions)
    first = accounts.create(None, "a@example.org", "", PASSWORD, "admin")
    accounts.create(None, "b@example.org", "", PASSWORD, "user")
    with api.sessions() as session:
        assert session.scalars(select(Conversation)).one().user_id == first.id


def test_short_secret_is_refused_everywhere() -> None:
    with pytest.raises(RuntimeError, match="32"):
        TokenSigner(Settings(_env_file=None, jwt_secret_key="short"))


def test_route_list_covers_the_application(visitor) -> None:
    hidden = [
        route.path
        for route in visitor.app.routes
        if isinstance(route, APIRoute) and not route.include_in_schema
    ]
    assert hidden == []
