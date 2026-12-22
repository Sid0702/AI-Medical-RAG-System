"""The ID of the request being handled, for logs and the audit trail."""

from contextvars import ContextVar

current_request_id: ContextVar[str | None] = ContextVar("current_request_id", default=None)
