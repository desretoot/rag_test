"""
RAG-пайплайн для ответов по документам со ссылками на источники.

Подход:
- извлекаем top-k фрагментов по семантической близости;
- генерируем ответ только по найденному контексту;
- явно сообщаем, если ответа в документе нет;
- прикладываем компактные и релевантные цитаты.
"""
from __future__ import annotations

import re

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from src.config import settings
from src.retrieval.store import DocumentStore


class Citation(BaseModel):
    """Одна ссылка: цитата и место в документе."""

    quote: str = Field(description="Цитата из фрагмента документа")
    source: str = Field(description="Имя файла или источник")
    page: str | None = Field(default=None, description="Номер страницы (если есть)")


class AnswerWithCitations(BaseModel):
    """Структурированный ответ пайплайна."""

    answer: str = Field(description="Ответ на основе контекста документа")
    citations: list[Citation] = Field(default_factory=list)
    answer_not_in_document: bool = Field(
        default=False,
        description="Признак того, что ответ в документе отсутствует",
    )


def _chunk_metadata_location(doc: Document) -> str:
    """Формирует строку местоположения из метаданных фрагмента."""
    meta = doc.metadata
    parts = [meta.get("filename") or meta.get("source", "document")]
    if meta.get("page") is not None:
        parts.append(f"page {meta['page']}")
    return ", ".join(str(p) for p in parts)


def _format_context(chunks: list[tuple[Document, float]]) -> str:
    """Форматирует найденные фрагменты в нумерованные блоки контекста."""
    blocks = []
    for i, (doc, _) in enumerate(chunks, 1):
        loc = _chunk_metadata_location(doc)
        blocks.append(f"[{i}] (Источник: {loc})\n{doc.page_content}")
    return "\n\n".join(blocks)


SYSTEM_PROMPT = """Ты — помощник по поиску в документах. Отвечай только на основе приведённых фрагментов документа. Язык ответа — русский.

1. Используй только текст из фрагментов ниже. Не привлекай внешние знания.
2. На каждое утверждение указывай источник: цитату и место в документе (название, страница).
3. Если ответа на вопрос в фрагментах НЕТ, напиши явно: «Ответ на этот вопрос в предоставленном документе отсутствует.» Не додумывай.
4. Не добавляй того, чего нет в фрагментах. Если информации не хватает — так и скажи, со ссылкой на источник.

Оформляй ссылки в тексте, например: (Источник: [название], стр. X: «цитата»). В конце можно перечислить «Источники» с цитатами и местами."""

USER_TEMPLATE = """Фрагменты документа:

{context}

Вопрос пользователя: {question}

Ответ (со ссылками на источники; если в документе нет ответа — скажи об этом явно):"""


class DocumentQAPipeline:
    """Сквозной пайплайн: поиск фрагментов + генерация обоснованного ответа."""

    def __init__(
        self,
        store: DocumentStore | None = None,
        llm_model: str | None = None,
        max_chunks: int | None = None,
    ):
        self.store = store or DocumentStore()
        api_key = settings.openrouter_api_key or None
        self.llm = ChatOpenAI(
            model=llm_model or settings.llm_model,
            api_key=api_key,
            base_url=settings.openrouter_url or None,
            temperature=0,
        )
        self.max_chunks = max_chunks or settings.max_retrieved_chunks
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", USER_TEMPLATE),
        ])
        self.chain = self.prompt | self.llm | StrOutputParser()

    def query(self, question: str) -> AnswerWithCitations:
        """Выполняет поиск и генерацию, возвращает ответ с цитатами."""
        chunks_with_scores = self.store.similarity_search_with_scores(
            question, k=self.max_chunks
        )
        if not chunks_with_scores:
            return AnswerWithCitations(
                answer="Документы не загружены. Сначала загрузите документ через /ingest.",
                answer_not_in_document=False,
            )

        context = _format_context(chunks_with_scores)
        raw_answer = self.chain.invoke({"context": context, "question": question})

        not_in_doc = _detect_not_in_document(raw_answer)
        citations = [] if not_in_doc else _extract_citations_from_answer(raw_answer, chunks_with_scores)

        return AnswerWithCitations(
            answer=raw_answer.strip(),
            citations=citations,
            answer_not_in_document=not_in_doc,
        )


def _detect_not_in_document(answer: str) -> bool:
    """Эвристика для определения явного сообщения «ответа в документе нет»."""
    lower = answer.lower()
    phrases = [
        "ответ на этот вопрос в предоставленном документе отсутствует",
        "в документе отсутствует",
        "в предоставленном документе отсутствует",
        "в документе не содержится",
        "нет информации",
        "не содержится в документе",
        "not present in the provided document",
        "not in the document",
        "does not contain",
        "no information",
    ]
    return any(p in lower for p in phrases)


def _extract_citations_from_answer(
    answer: str, chunks: list[tuple[Document, float]]
) -> list[Citation]:
    """Возвращает цитаты из фрагментов, лучше всего поддерживающих утверждения ответа."""
    normalized_chunks = [(doc, max(0.0, float(score))) for doc, score in chunks]
    sentences = _split_answer_into_claims(answer)
    selected: list[tuple[Document, str, float]] = []

    for sentence in sentences:
        best_doc: Document | None = None
        best_quote = ""
        best_score = 0.0
        for doc, retrieval_score in normalized_chunks:
            support_score, quote = _score_sentence_support(sentence, doc.page_content)
            combined = 0.75 * support_score + 0.25 * min(retrieval_score, 1.0)
            if combined > best_score:
                best_score = combined
                best_doc = doc
                best_quote = quote
        if best_doc is not None and best_score >= 0.08:
            selected.append((best_doc, best_quote, best_score))

    if not selected and normalized_chunks:
        fallback_doc = normalized_chunks[0][0]
        selected.append((fallback_doc, _compact_quote(fallback_doc.page_content), 0.0))

    citations: list[Citation] = []
    seen_keys: set[tuple[str, str | None]] = set()
    for doc, quote, _ in sorted(selected, key=lambda item: item[2], reverse=True):
        source = doc.metadata.get("filename") or doc.metadata.get("source", "document")
        page = str(doc.metadata["page"]) if doc.metadata.get("page") is not None else None
        dedupe_key = (str(source), page)
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        citations.append(
            Citation(
                quote=quote,
                source=str(source),
                page=page,
            )
        )
        if len(citations) >= 3:
            break
    return citations


def _split_answer_into_claims(answer: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
    cleaned: list[str] = []
    for sentence in sentences:
        s = sentence.strip()
        if not s:
            continue
        if _detect_not_in_document(s):
            continue
        if len(s) < 12:
            continue
        cleaned.append(s)
    return cleaned


def _score_sentence_support(sentence: str, chunk_text: str) -> tuple[float, str]:
    sentence_tokens = _tokenize(sentence)
    chunk_tokens = _tokenize(chunk_text)
    if not sentence_tokens or not chunk_tokens:
        return 0.0, _compact_quote(chunk_text)

    chunk_token_set = set(chunk_tokens)
    overlap = [t for t in sentence_tokens if t in chunk_token_set]
    if not overlap:
        return 0.0, _compact_quote(chunk_text)

    coverage = len(set(overlap)) / max(len(set(sentence_tokens)), 1)
    quote = _extract_quote_window(chunk_text, overlap)
    return coverage, quote


def _extract_quote_window(chunk_text: str, tokens: list[str], window: int = 600) -> str:
    lowered = chunk_text.lower()
    anchor = max(tokens, key=len) if tokens else ""
    start_idx = lowered.find(anchor)
    if start_idx < 0:
        return _compact_quote(chunk_text)
    left = max(0, start_idx - window // 2)
    right = min(len(chunk_text), left + window)
    return _compact_quote(chunk_text[left:right])


def _compact_quote(text: str, max_len: int = 500) -> str:
    normalized = " ".join((text or "").split())
    if len(normalized) <= max_len:
        return normalized
    return normalized[: max_len - 3] + "..."


def _tokenize(text: str) -> list[str]:
    stop_words = {
        "и",
        "в",
        "на",
        "по",
        "с",
        "к",
        "из",
        "для",
        "что",
        "это",
        "как",
        "или",
        "а",
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
    }
    tokens = re.findall(r"[A-Za-zА-Яа-яЁё0-9]{2,}", text.lower())
    return [t for t in tokens if t not in stop_words]
