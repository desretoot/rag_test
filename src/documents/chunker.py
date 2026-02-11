"""
Стратегия разбиения текста для RAG.

Используется RecursiveCharacterTextSplitter (по умолчанию в LangChain): разбиение по
абзацам/предложениям/словам с учётом chunk_size и перекрытия, с сохранением
метаданных (источник, страница) для ссылок в ответах.
"""
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import settings


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Разбивает документы на перекрывающиеся фрагменты с сохранением метаданных для ссылок."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)
