"""Short-lived signed tokens."""

import logging
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta

import jwt

from medical_rag.core.settings import MIN_JWT_SECRET_LENGTH, Settings
from medical_rag.storage.models import utc_now

logger = logging.getLogger(__name__)

_ALGORITHM = "HS256"


@dataclass(frozen=True)
class Claims:
    user_id: str
    session_id: str
    csrf: str
    expires_at: datetime


class TokenSigner:
    def __init__(self, settings: Settings) -> None:
        secret = settings.jwt_secret_key.get_secret_value()
        if not secret:
            # Production refuses to start without a secret; see Settings.
            logger.warning("JWT_SECRET_KEY is empty: everyone is signed out at each restart")
            secret = secrets.token_urlsafe(48)
        elif len(secret) < MIN_JWT_SECRET_LENGTH:
            raise RuntimeError(f"JWT_SECRET_KEY needs at least {MIN_JWT_SECRET_LENGTH} characters")
        self._secret = secret
        self._lifetime = timedelta(minutes=settings.access_token_minutes)

    def sign(self, user_id: str, session_id: str, csrf: str) -> str:
        now = utc_now()
        return jwt.encode(
            {
                "sub": user_id,
                "sid": session_id,
                "csrf": csrf,
                "iat": now,
                "exp": now + self._lifetime,
            },
            self._secret,
            algorithm=_ALGORITHM,
        )

    def read(self, token: str) -> Claims | None:
        try:
            claims = jwt.decode(
                token,
                self._secret,
                algorithms=[_ALGORITHM],
                options={"require": ["exp", "sub", "sid", "csrf"]},
            )
        except jwt.InvalidTokenError:
            return None
        expires_at = datetime.fromtimestamp(claims["exp"], utc_now().tzinfo)
        return Claims(claims["sub"], str(claims["sid"]), str(claims["csrf"]), expires_at)

    def is_half_spent(self, claims: Claims) -> bool:
        return claims.expires_at - utc_now() < self._lifetime / 2
