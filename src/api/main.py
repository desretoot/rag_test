"""
FastAPI-сервис для вопросов и ответов по документам.

Эндпоинты:
- POST /ingest: загрузка документов (файлы или JSON с содержимым), разбиение и индексация.
- POST /query: запрос на естественном языке; возвращает ответ со ссылками на источники.
- GET /health: проверка работоспособности для деплоя.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.agent.pipeline import DocumentQAPipeline, AnswerWithCitations
from src.config import settings
from src.documents.loader import load_documents, DocumentInput
from src.documents.chunker import chunk_documents
from src.retrieval.store import DocumentStore


app = FastAPI(
    title="Document Q&A Agent",
    description="Сервис вопросов и ответов по документам (RAG). Язык: русский. Ответы только по содержимому загруженных документов, со ссылками на источник.",
    version="0.1.0",
)


# Общее хранилище и пайплайн (ленивая инициализация, чтобы /health не падал без настроек)
_store: DocumentStore | None = None
_pipeline: DocumentQAPipeline | None = None


def _get_pipeline() -> DocumentQAPipeline:
    global _store, _pipeline
    if _pipeline is None:
        _store = _store or DocumentStore()
        _pipeline = DocumentQAPipeline(store=_store)
    return _pipeline


class QueryRequest(BaseModel):
    """Тело запроса для /query."""

    query: str = Field(..., min_length=1, description="Вопрос на естественном языке")


class QueryResponse(BaseModel):
    """Ответ: текст ответа, ссылки на источники и флаг отсутствия ответа в документе."""

    answer: str
    citations: list[dict[str, Any]]
    answer_not_in_document: bool


class IngestResponse(BaseModel):
    """Ответ после приёма документов."""

    status: str = "ok"
    chunks_indexed: int
    message: str


@app.get("/health")
def health() -> dict[str, str]:
    """Проверка работоспособности для балансировщиков и оркестрации."""
    return {"status": "ok", "service": "document-qa-agent"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    """
    Отвечает на вопрос на естественном языке только по проиндексированному содержимому документов.
    Возвращает ответ, ссылки (цитата + место) и признак отсутствия ответа в документе.
    """
    # Ensure an LLM API key is available (OpenRouter)
    if not settings.openrouter_api_key:
        raise HTTPException(
            status_code=503,
            detail="LLM API key не задан. Укажите OPENROUTER_API_KEY.",
        )
    pipeline = _get_pipeline()
    result: AnswerWithCitations = pipeline.query(request.query)
    return QueryResponse(
        answer=result.answer,
        citations=[c.model_dump() for c in result.citations],
        answer_not_in_document=result.answer_not_in_document,
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(
    files: list[UploadFile] | None = File(None),
    clear_existing: bool = Form(False),
) -> IngestResponse:
    """
    Приём документов: загрузка файлов (PDF, TXT, MD) или отправка содержимого через форму.
    Опционально очистка существующего индекса перед приёмом.
    """
    global _store
    inputs: list[DocumentInput] = []

    if files:
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for f in files:
                if not f.filename:
                    continue
                safe_name = Path(f.filename).name
                suffix = Path(safe_name).suffix.lower()
                if suffix not in (".pdf", ".txt", ".md", ".text", ".png", ".jpg", ".jpeg"):
                    raise HTTPException(
                        status_code=400,
                        detail="Неподдерживаемый тип файла. Используйте .pdf, .txt, .md, .png или .jpg",
                    )
                content = f.file.read()
                if suffix == ".pdf" or suffix in (".png", ".jpg", ".jpeg"):
                    path = tmp_path / safe_name
                    path.write_bytes(content)
                    inputs.append(DocumentInput(path=str(path)))
                else:
                    try:
                        text = content.decode("utf-8")
                    except UnicodeDecodeError:
                        text = content.decode("utf-8", errors="replace")
                    inputs.append(DocumentInput(content=text, filename=safe_name))

            if not inputs:
                raise HTTPException(
                    status_code=400,
                    detail="Документы не переданы. Загрузите хотя бы один файл (PDF, TXT или MD).",
                )

            if clear_existing:
                store_for_clear = _store or DocumentStore()
                store_for_clear.clear()
                _store = store_for_clear

            try:
                documents = list(load_documents(inputs))
            except FileNotFoundError as e:
                raise HTTPException(status_code=400, detail=str(e))
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
    else:
        raise HTTPException(
            status_code=400,
            detail="Документы не переданы. Загрузите хотя бы один файл (PDF, TXT или MD).",
        )

    if not documents:
        raise HTTPException(status_code=400, detail="Не удалось извлечь текст из загруженных файлов.")

    chunks = chunk_documents(documents)
    store = _store or DocumentStore()
    try:
        store.add_documents(chunks)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    # persist for reuse in /query
    _store = store

    return IngestResponse(
        chunks_indexed=len(chunks),
        message=f"Проиндексировано фрагментов: {len(chunks)}, документов: {len(documents)}.",
    )


@app.exception_handler(Exception)
def global_exception_handler(request, exc):
    """Возвращает 500 с сообщением при необработанных ошибках."""
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc)},
    )
