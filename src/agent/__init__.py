"""RAG-агент: поиск + генерация ответа со ссылками на источники."""
from .pipeline import DocumentQAPipeline, AnswerWithCitations

__all__ = ["DocumentQAPipeline", "AnswerWithCitations"]
