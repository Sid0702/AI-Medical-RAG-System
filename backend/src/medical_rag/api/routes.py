"""HTTP routes. They translate between HTTP and the services and hold no other logic."""

import json
import logging
import queue
import threading
from collections.abc import Iterator
from typing import Annotated
from urllib.parse import unquote

from fastapi import APIRouter, Depends, Header, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from medical_rag.api.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationDetail,
    ConversationOut,
    DocumentOut,
    ErrorOut,
    HealthOut,
    LoginRequest,
    MessageOut,
    PasswordChange,
    ReadyOut,
    SessionOut,
    UserCreate,
    UserOut,
    UserUpdate,
)
from medical_rag.api.security import (
    Me,
    Use,
    administrator,
    clear_cookie,
    set_cookie,
    signed_in,
)
from medical_rag.core.errors import AppError
from medical_rag.documents.service import clean_filename

logger = logging.getLogger(__name__)


router = APIRouter(prefix="/api/v1", responses={"default": {"model": ErrorOut}})
# Everything on this router needs a signed-in user. Only add to `public` on purpose.
private = APIRouter(dependencies=[Depends(signed_in)])
admin = APIRouter(prefix="/users", dependencies=[Depends(administrator)])
public = APIRouter()


@public.get("/health")
def health() -> HealthOut:
    return HealthOut()


@public.get("/ready")
def ready(services: Use, response: Response) -> ReadyOut:
    try:
        with services.engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        database = True
    except SQLAlchemyError:
        database = False
    language_model = services.model.is_ready()
    result = ReadyOut(
        ready=database and language_model, database=database, language_model=language_model
    )
    response.status_code = 200 if result.ready else 503
    return result


@public.post("/auth/login")
def login(body: LoginRequest, services: Use, response: Response) -> SessionOut:
    identity = services.accounts.sign_in(body.email, body.password.get_secret_value())
    set_cookie(response, identity.new_token or "", services.settings)
    return SessionOut.build(identity)


@private.get("/auth/me")
def who_am_i(me: Me) -> SessionOut:
    return SessionOut.build(me)


@private.post("/auth/logout", status_code=204)
def logout(services: Use, me: Me, response: Response) -> None:
    services.accounts.sign_out(me)
    clear_cookie(response, services.settings)


@private.post("/auth/password", status_code=204)
def change_password(body: PasswordChange, services: Use, me: Me) -> None:
    services.accounts.change_password(
        me, body.current_password.get_secret_value(), body.new_password.get_secret_value()
    )


@admin.get("")
def list_users(services: Use) -> list[UserOut]:
    return [UserOut.build(user) for user in services.accounts.users()]


@admin.post("", status_code=201)
def create_user(body: UserCreate, services: Use, me: Me) -> UserOut:
    user = services.accounts.create(
        me.user.id, body.email, body.display_name, body.password.get_secret_value(), body.role
    )
    return UserOut.build(user)


@admin.patch("/{user_id}")
def update_user(user_id: str, body: UserUpdate, services: Use, me: Me) -> UserOut:
    password = body.password.get_secret_value() if body.password else None
    user = services.accounts.update(
        me.user.id, user_id, is_active=body.is_active, role=body.role, password=password
    )
    return UserOut.build(user)


@private.post("/chat")
def chat(body: ChatRequest, services: Use, me: Me) -> ChatResponse:
    conversation_id, saved = services.conversations.ask(
        me.user.id, body.question, body.conversation_id
    )
    return ChatResponse(conversation_id=conversation_id, message=MessageOut.build(saved))


@private.post("/chat/stream", response_class=StreamingResponse)
def chat_stream(body: ChatRequest, services: Use, me: Me, request: Request) -> StreamingResponse:
    """Server-sent events: `stage` while working, then one `answer` or `error`.

    The answer comes in one piece, because it is only shown after its citations are checked.
    """
    if body.conversation_id is not None:
        services.conversations.check(
            me.user.id, body.conversation_id
        )  # a normal 404 before streaming
    request_id: str = request.state.request_id
    events: queue.SimpleQueue[tuple[str, object] | None] = queue.SimpleQueue()

    def work() -> None:
        try:
            conversation_id, saved = services.conversations.ask(
                me.user.id,
                body.question,
                body.conversation_id,
                lambda stage: events.put(("stage", {"stage": stage.value})),
            )
            answer = ChatResponse(conversation_id=conversation_id, message=MessageOut.build(saved))
            events.put(("answer", answer.model_dump(mode="json")))
        except AppError as error:
            events.put(("error", _stream_error(error.code, error.message, request_id)))
        except Exception:
            logger.exception("Chat failed", extra={"request_id": request_id})
            events.put(
                ("error", _stream_error("internal_error", "Something went wrong.", request_id))
            )
        finally:
            events.put(None)

    def stream() -> Iterator[str]:
        # The work continues if the reader leaves, so the answer is in the conversation later.
        threading.Thread(target=work, daemon=True).start()
        while (event := events.get()) is not None:
            yield f"event: {event[0]}\ndata: {json.dumps(event[1], ensure_ascii=False)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


def _stream_error(code: str, message: str, request_id: str) -> object:
    return {"error": {"code": code, "message": message, "request_id": request_id}}


@private.get("/conversations")
def list_conversations(services: Use, me: Me) -> list[ConversationOut]:
    return [ConversationOut.build(c) for c in services.conversations.recent(me.user.id)]


@private.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str, services: Use, me: Me) -> ConversationDetail:
    conversation, messages = services.conversations.get(me.user.id, conversation_id)
    return ConversationDetail(
        **ConversationOut.build(conversation).model_dump(),
        messages=[MessageOut.build(message) for message in messages],
    )


@private.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str, services: Use, me: Me) -> None:
    services.conversations.delete(me.user.id, conversation_id)


@private.post(
    "/documents",
    status_code=202,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/pdf": {"schema": {"type": "string", "format": "binary"}}},
        }
    },
)
async def upload_document(
    request: Request,
    response: Response,
    services: Use,
    me: Me,
    x_filename: Annotated[str, Header(max_length=1000)],
) -> DocumentOut:
    """Send the PDF itself as the body and its URL-encoded name in `X-Filename`.

    202 means accepted for processing; 200 means the same file was already there.
    """
    if request.headers.get("content-type", "").split(";")[0].strip() != "application/pdf":
        raise AppError(415, "not_a_pdf", "Only PDF files can be uploaded.")
    filename = clean_filename(unquote(x_filename))
    received = await services.documents.receive(request.stream())
    document_id, is_new = await run_in_threadpool(
        services.documents.add, me.user.id, *received, filename
    )
    response.status_code = 202 if is_new else 200
    return DocumentOut.build(
        await run_in_threadpool(services.documents.get, me.user.id, document_id)
    )


@private.get("/documents")
def list_documents(services: Use, me: Me) -> list[DocumentOut]:
    return [DocumentOut.build(info) for info in services.documents.all(me.user.id)]


@private.get("/documents/{document_id}")
def get_document(document_id: str, services: Use, me: Me) -> DocumentOut:
    return DocumentOut.build(services.documents.get(me.user.id, document_id))


@private.get(
    "/documents/{document_id}/pages/{page_number}",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
def get_page_image(document_id: str, page_number: int, services: Use, me: Me) -> Response:
    image = services.documents.page_image(me.user.id, document_id, page_number)
    return Response(image, media_type="image/png")


@private.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: str, services: Use, me: Me) -> None:
    services.documents.delete(me.user.id, document_id)


for part in (public, private, admin):
    router.include_router(part)
