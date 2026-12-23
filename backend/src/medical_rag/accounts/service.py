"""Create accounts and sign people in and out."""

import re
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, timedelta
from typing import Literal

from pwdlib import PasswordHash
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, sessionmaker

from medical_rag.accounts import audit
from medical_rag.accounts.tokens import TokenSigner
from medical_rag.core.errors import AppError, not_found
from medical_rag.core.settings import Settings
from medical_rag.storage.models import AuthSession, Conversation, Document, User, utc_now

Role = Literal["user", "admin"]

MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 128
_EMAIL = re.compile(r"[^@\s]{1,64}@[^@\s]+\.[^@\s]+")
_ATTEMPTS = 5
_WINDOW_SECONDS = 15 * 60


@dataclass(frozen=True)
class Identity:
    user: User
    session_id: str
    csrf: str
    new_token: str | None = None  # set when the token should be replaced


class AttemptLimit:
    """Stops password guessing. Kept in memory, because the API is one process."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._failures: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def check(self, email: str) -> None:
        with self._lock:
            oldest_allowed = self._clock() - _WINDOW_SECONDS
            self._failures = {
                key: recent
                for key, times in self._failures.items()
                if (recent := [t for t in times if t > oldest_allowed])
            }
            if len(self._failures.get(email, [])) >= _ATTEMPTS:
                raise AppError(
                    429, "too_many_attempts", "Too many failed attempts. Try again in 15 minutes."
                )

    def failed(self, email: str) -> None:
        with self._lock:
            self._failures.setdefault(email, []).append(self._clock())

    def succeeded(self, email: str) -> None:
        with self._lock:
            self._failures.pop(email, None)


def normal_email(raw: str) -> str:
    email = raw.strip().lower()
    if len(email) > 254 or not _EMAIL.fullmatch(email):
        raise AppError(422, "invalid_email", "Enter a valid e-mail address.")
    return email


def _check_password(password: str) -> None:
    if not MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH:
        raise AppError(
            422,
            "weak_password",
            f"Use {MIN_PASSWORD_LENGTH} to {MAX_PASSWORD_LENGTH} characters.",
        )


class AccountService:
    def __init__(self, settings: Settings, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions
        self._tokens = TokenSigner(settings)
        self._session_lifetime = timedelta(hours=settings.session_hours)
        self._hasher = PasswordHash.recommended()  # Argon2id
        self._limit = AttemptLimit()
        # Checked for unknown addresses, so that both cases take equally long.
        self._decoy = self._hasher.hash(secrets.token_urlsafe(16))

    def sign_in(self, email: str, password: str) -> Identity:
        email = email.strip().lower()
        self._limit.check(email)
        with self._sessions() as session:
            user = session.scalar(select(User).where(User.email == email))
            valid = self._hasher.verify(
                password[: MAX_PASSWORD_LENGTH + 1], user.password_hash if user else self._decoy
            )
            if user is None or not valid or not user.is_active:
                self._limit.failed(email)
                user_id = user.id if user else None
                audit.record(session, None, "auth.login", "user", user_id, "denied")
                session.commit()
                raise AppError(401, "wrong_credentials", "The e-mail or password is wrong.")
            self._limit.succeeded(email)
            now = utc_now()
            opened = AuthSession(user_id=user.id, expires_at=now + self._session_lifetime)
            session.add(opened)
            session.flush()
            user.last_login_at = now
            audit.record(session, user.id, "auth.login", "user", user.id)
            session.commit()
            csrf = secrets.token_urlsafe(24)
            return Identity(user, opened.id, csrf, self._tokens.sign(user.id, opened.id, csrf))

    def identify(self, token: str | None) -> Identity:
        """Resolve a token against the database, so that signing out takes effect at once."""
        claims = self._tokens.read(token) if token else None
        if claims is None:
            raise _signed_out()
        with self._sessions() as session:
            opened = session.get(AuthSession, claims.session_id)
            user = session.get(User, claims.user_id)
        if (
            opened is None
            or user is None
            or opened.user_id != user.id
            or opened.revoked_at is not None
            or opened.expires_at.replace(tzinfo=UTC) <= utc_now()
            or not user.is_active
        ):
            raise _signed_out()
        new_token = None
        if self._tokens.is_half_spent(claims):
            new_token = self._tokens.sign(user.id, opened.id, claims.csrf)
        return Identity(user, opened.id, claims.csrf, new_token)

    def sign_out(self, identity: Identity) -> None:
        with self._sessions() as session:
            session.get_one(AuthSession, identity.session_id).revoked_at = utc_now()
            audit.record(session, identity.user.id, "auth.logout", "user", identity.user.id)
            session.commit()

    def change_password(self, identity: Identity, current: str, new: str) -> None:
        """Change one's own password and end all other sign-ins."""
        _check_password(new)
        self._limit.check(identity.user.email)
        with self._sessions() as session:
            user = session.get_one(User, identity.user.id)
            if not self._hasher.verify(current[: MAX_PASSWORD_LENGTH + 1], user.password_hash):
                self._limit.failed(user.email)
                raise AppError(403, "wrong_credentials", "The current password is wrong.")
            user.password_hash = self._hasher.hash(new)
            _end_sessions(session, user.id, keep=identity.session_id)
            audit.record(session, user.id, "user.password", "user", user.id)
            session.commit()

    def users(self) -> list[User]:
        with self._sessions() as session:
            return list(session.scalars(select(User).order_by(User.email)))

    def create(
        self, actor_id: str | None, email: str, name: str, password: str, role: Role
    ) -> User:
        """Create an account. The very first one takes over data from before accounts existed."""
        email = normal_email(email)
        _check_password(password)
        password_hash = self._hasher.hash(password)
        with self._sessions() as session:
            if session.scalar(select(User.id).where(User.email == email)):
                raise AppError(409, "email_taken", "This e-mail address already has an account.")
            is_first = not session.scalar(select(func.count()).select_from(User))
            user = User(
                email=email,
                display_name=" ".join(name.split()) or email.split("@")[0],
                password_hash=password_hash,
                role=role,
            )
            session.add(user)
            session.flush()
            if is_first:
                session.execute(
                    update(Document)
                    .where(Document.visibility == "private", Document.owner_id.is_(None))
                    .values(owner_id=user.id)
                )
                session.execute(
                    update(Conversation)
                    .where(Conversation.user_id.is_(None))
                    .values(user_id=user.id)
                )
            audit.record(session, actor_id, "user.create", "user", user.id)
            session.commit()
            return user

    def update(
        self,
        actor_id: str | None,
        user_id: str,
        *,
        is_active: bool | None = None,
        role: Role | None = None,
        password: str | None = None,
    ) -> User:
        """Change an account. Anything that lowers trust ends that person's sign-ins."""
        if password is not None:
            _check_password(password)
        with self._sessions() as session:
            user = session.get(User, user_id)
            if user is None:
                raise not_found("User")
            if role is not None:
                user.role = role
            if is_active is not None:
                user.is_active = is_active
            if password is not None:
                user.password_hash = self._hasher.hash(password)
            session.flush()
            admins = session.scalar(
                select(func.count())
                .select_from(User)
                .where(User.role == "admin", User.is_active.is_(True))
            )
            if not admins:
                raise AppError(409, "last_admin", "At least one active administrator is needed.")
            _end_sessions(session, user.id)
            audit.record(session, actor_id, "user.update", "user", user.id)
            session.commit()
            return user

    def find(self, email: str) -> User:
        with self._sessions() as session:
            user = session.scalar(select(User).where(User.email == normal_email(email)))
            if user is None:
                raise not_found("User")
            return user


def _end_sessions(session: Session, user_id: str, keep: str | None = None) -> None:
    session.execute(
        update(AuthSession)
        .where(
            AuthSession.user_id == user_id,
            AuthSession.revoked_at.is_(None),
            AuthSession.id != (keep or ""),
        )
        .values(revoked_at=utc_now())
    )


def _signed_out() -> AppError:
    return AppError(401, "not_signed_in", "Please sign in.")
