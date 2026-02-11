"""Запуск API-сервера вопросов и ответов по документам."""
import os

import uvicorn

if __name__ == "__main__":
    # На Windows autoreload может падать с PermissionError в некоторых окружениях.
    # Включаем reload только по явному флагу окружения.
    reload_enabled = os.environ.get("UVICORN_RELOAD", "").lower() in {"1", "true", "yes"}
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=reload_enabled,
    )
