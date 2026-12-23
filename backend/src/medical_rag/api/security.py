"""Turn the session cookie into a user."""

import secrets
from typing import Annotated

from fastapi import Depends, Header, Request, Response

from medical_rag.accounts.service import Identity
from medical_rag.api.services import Services
from medical_rag.core.errors import AppError
from medical_rag.core.settings import Settings

COOKIE = "medical_rag_session"
_READ_ONLY = ("GET", "HEAD", "OPTIONS")


def _services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


Use = Annotated[Services, Depends(_services)]


def set_cookie(response: Response, token: str, settings: Settings) -> None:
    response.set_cookie(
        COOKIE,
        token,
        max_age=settings.session_hours * 3600,
        path="/api",
        httponly=True,  # scripts cannot read it
        samesite="strict",  # other websites cannot use it
        secure=settings.app_env == "production",  # local development has no HTTPS
    )


def clear_cookie(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        COOKIE,
        path="/api",
        httponly=True,
        samesite="strict",
        secure=settings.app_env == "production",
    )


def signed_in(
    request: Request,
    response: Response,
    services: Use,
    x_csrf_token: Annotated[str, Header(max_length=100)] = "",
) -> Identity:
    identity = services.accounts.identify(request.cookies.get(COOKIE))
    if request.method not in _READ_ONLY and not secrets.compare_digest(
        x_csrf_token.encode(), identity.csrf.encode()
    ):
        raise AppError(403, "csrf_failed", "Reload the page and try again.")
    if identity.new_token:
        set_cookie(response, identity.new_token, services.settings)
    return identity


Me = Annotated[Identity, Depends(signed_in)]


def administrator(me: Me) -> None:
    if me.user.role != "admin":
        raise AppError(403, "admin_only", "Only administrators can do this.")
