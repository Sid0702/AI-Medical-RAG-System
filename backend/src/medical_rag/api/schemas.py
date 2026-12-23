"""Request and response bodies."""

from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, SecretStr, StringConstraints

from medical_rag.accounts.service import Identity, Role
from medical_rag.conversations.service import SavedMessage
from medical_rag.documents.service import DocumentInfo
from medical_rag.generation.answering import Status
from medical_rag.storage.models import Conversation, User

# SQLite drops the time zone; every stored time is UTC.
UtcTime = Annotated[
    datetime, AfterValidator(lambda t: t.replace(tzinfo=UTC) if t.tzinfo is None else t)
]


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: Annotated[str, StringConstraints(max_length=254)]
    password: SecretStr


class PasswordChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_password: SecretStr
    new_password: SecretStr


class UserCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: Annotated[str, StringConstraints(max_length=254)]
    display_name: Annotated[str, StringConstraints(max_length=100)] = ""
    password: SecretStr
    role: Role = "user"


class UserUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_active: bool | None = None
    role: Role | None = None
    password: SecretStr | None = None


class UserOut(BaseModel):
    id: str
    email: str
    display_name: str
    role: Role
    is_active: bool
    created_at: UtcTime
    last_login_at: UtcTime | None

    @classmethod
    def build(cls, user: User) -> "UserOut":
        return cls.model_validate(user, from_attributes=True)


class SessionOut(BaseModel):
    user: UserOut
    csrf_token: str  # send it as X-CSRF-Token with every request that changes something

    @classmethod
    def build(cls, identity: Identity) -> "SessionOut":
        return cls(user=UserOut.build(identity.user), csrf_token=identity.csrf)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1000)
    ]
    conversation_id: Annotated[str, StringConstraints(max_length=36)] | None = None


class StatementOut(BaseModel):
    text: str
    sources: list[int]  # positions in `citations`, starting at 1


class CitationOut(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    page_start: int  # position in the PDF
    page_end: int
    page_label_start: str | None  # printed on the page
    page_label_end: str | None
    passage: str | None  # null when the document was deleted or processed again


class MessageOut(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    status: Status | None
    error_code: str | None
    statements: list[StatementOut]
    citations: list[CitationOut]
    created_at: UtcTime

    @classmethod
    def build(cls, saved: SavedMessage) -> "MessageOut":
        message, answer = saved.message, saved.message.answer or {}
        return cls.model_validate(
            {
                "id": message.id,
                "role": message.role,
                "content": message.content,
                "status": message.status,
                "error_code": answer.get("error_code"),
                "statements": answer.get("statements", []),
                "citations": [
                    {**citation, "passage": saved.passages.get(citation["chunk_id"])}
                    for citation in answer.get("citations", [])
                ],
                "created_at": message.created_at,
            }
        )


class ChatResponse(BaseModel):
    conversation_id: str
    message: MessageOut


class ConversationOut(BaseModel):
    id: str
    title: str
    created_at: UtcTime
    updated_at: UtcTime

    @classmethod
    def build(cls, conversation: Conversation) -> "ConversationOut":
        return cls.model_validate(conversation, from_attributes=True)


class ConversationDetail(ConversationOut):
    messages: list[MessageOut]


class DocumentOut(BaseModel):
    id: str
    title: str
    filename: str
    visibility: Literal["private", "library"]
    status: Literal["queued", "processing", "processed", "indexed", "failed"]
    error_code: str | None
    size_bytes: int
    page_count: int
    unreadable_pages: int
    created_at: UtcTime

    @classmethod
    def build(cls, info: DocumentInfo) -> "DocumentOut":
        document = info.document
        return cls.model_validate(
            {
                **{
                    name: getattr(document, name)
                    for name in (
                        "id title visibility status size_bytes page_count created_at".split()
                    )
                },
                "filename": document.original_filename,
                "error_code": info.error_code,
                "unreadable_pages": info.unreadable_pages,
            }
        )


class HealthOut(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyOut(BaseModel):
    ready: bool
    database: bool
    language_model: bool


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorOut(BaseModel):
    error: ErrorBody
