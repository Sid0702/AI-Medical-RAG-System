"""Start the API: `python -m medical_rag.api`."""

import uvicorn

from medical_rag.api.app import create_app
from medical_rag.core.logs import configure_logging
from medical_rag.core.settings import get_settings

if __name__ == "__main__":
    settings = get_settings()
    configure_logging(settings.log_level)
    uvicorn.run(
        create_app(settings),
        host=settings.api_host,
        port=settings.api_port,
        access_log=False,  # replaced by a log without addresses and query strings
        log_config=None,
    )
