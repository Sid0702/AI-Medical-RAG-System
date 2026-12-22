"""Create the FastAPI application."""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from medical_rag.api import middleware, services
from medical_rag.api.routes import router
from medical_rag.core.settings import Settings


def create_app(
    settings: Settings, make_parts: Callable[[Settings], services.Parts] = services.real_parts
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Models load once here, so the first question is not slow.
        app.state.services = services.start(settings, make_parts(settings))
        try:
            yield
        finally:
            app.state.services.close()

    app = FastAPI(title="AI Medical RAG", version="0.1.0", lifespan=lifespan)
    middleware.install(app, settings.allowed_hosts)
    app.include_router(router)
    return app
