"""Errors that are safe to show to a user."""


class AppError(Exception):
    """`message` must never contain questions, document text or internal details."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def not_found(what: str) -> AppError:
    return AppError(404, "not_found", f"{what} not found.")
