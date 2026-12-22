"""Request IDs, access log and error replies."""

import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Collection
from urllib.parse import urlsplit

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from medical_rag.api.schemas import ErrorBody, ErrorOut
from medical_rag.core.context import current_request_id
from medical_rag.core.errors import AppError

logger = logging.getLogger("medical_rag.requests")


def _error(request: Request, status: int, code: str, message: str) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "")
    body = ErrorOut(error=ErrorBody(code=code, message=message, request_id=request_id))
    return JSONResponse(body.model_dump(), status_code=status)


def _is_foreign(request: Request, allowed_hosts: Collection[str]) -> bool:
    """Whether another website or computer is calling. Sign-in protects the data; this also keeps
    pages the user happens to visit from reaching the API at all."""
    origin = request.headers.get("origin")
    host = request.headers.get("host", "")
    names = [urlsplit(f"//{host}").hostname]
    if origin is not None:
        names.append(urlsplit(origin).hostname)
    return any(name not in allowed_hosts for name in names)


def _route_template(request: Request) -> str:
    if request.scope.get("route") is None:
        return "unmatched"
    path = request.url.path
    for name, value in request.path_params.items():
        path = path.replace(str(value), f"{{{name}}}")
    return path


def install(app: FastAPI, allowed_hosts: Collection[str]) -> None:
    @app.middleware("http")
    async def _observe(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request.state.request_id = str(uuid.uuid4())
        current_request_id.set(request.state.request_id)
        started = time.perf_counter()
        if _is_foreign(request, allowed_hosts):
            response: Response = _error(
                request, 403, "foreign_origin", "This address may not use the API."
            )
        else:
            try:
                response = await call_next(request)
            except Exception:
                logger.exception("Unhandled error", extra={"request_id": request.state.request_id})
                response = _error(request, 500, "internal_error", "Something went wrong.")
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        logger.info(
            "Request",
            extra={
                "request_id": request.state.request_id,
                "method": request.method,
                # The template, not the address, which could hold anything a caller typed.
                "route": _route_template(request),
                "status": response.status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000),
            },
        )
        return response

    @app.exception_handler(AppError)
    async def _app_error(request: Request, error: AppError) -> JSONResponse:
        return _error(request, error.status, error.code, error.message)

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, error: RequestValidationError) -> JSONResponse:
        # The default reply repeats the input. Only name the fields.
        fields = sorted({str(item["loc"][-1]) for item in error.errors() if item["loc"]})
        return _error(request, 422, "invalid_request", f"Check: {', '.join(fields) or 'body'}.")

    @app.exception_handler(HTTPException)
    async def _http(request: Request, error: HTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(error.status_code, "http_error")
        return _error(request, error.status_code, code, "This request is not possible.")
