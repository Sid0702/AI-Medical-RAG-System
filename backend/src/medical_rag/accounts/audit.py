"""Record security-relevant actions in the same transaction as the action itself."""

from typing import Literal

from sqlalchemy.orm import Session

from medical_rag.core.context import current_request_id
from medical_rag.storage.models import AuditEvent


def record(
    session: Session,
    actor_user_id: str | None,
    action: str,
    resource_type: str,
    resource_id: str | None = None,
    outcome: Literal["success", "denied"] = "success",
) -> None:
    """Pass IDs only: no e-mail addresses, file names or text."""
    session.add(
        AuditEvent(
            actor_user_id=actor_user_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            outcome=outcome,
            request_id=current_request_id.get(),
        )
    )
