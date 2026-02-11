"""
Vector store for document chunks using FAISS with persistence.

Embeddings are computed locally via sentence-transformers (BGE).
"""
from __future__ import annotations

from langchain_core.documents import Document

from src.config import settings
import faiss  # type: ignore
import numpy as np  # type: ignore
from pathlib import Path
from typing import List
import json


class LocalSentenceTransformersEmbeddings:
    """Local embeddings via sentence-transformers (BGE)."""

    def __init__(
        self,
        model_name: str | None = None,
        models_dir: str | None = None,
        device: str | None = None,
    ):
        try:
            from sentence_transformers import SentenceTransformer
            import torch
        except Exception:
            raise RuntimeError(
                "sentence-transformers (and its dependencies) are required.\n"
                "Install with: pip install sentence-transformers torch huggingface-hub"
            )

        model_name = model_name or "BAAI/bge-m3"
        model = None
        if models_dir:
            local_path = Path(models_dir) / model_name
            if local_path.exists():
                model = SentenceTransformer(str(local_path))
        if model is None:
            chosen_device = device or "auto"
            if chosen_device == "auto":
                chosen_device = "cuda" if torch.cuda.is_available() else "cpu"
            if chosen_device == "cuda" and not torch.cuda.is_available():
                chosen_device = "cpu"
            model = SentenceTransformer(model_name, device=chosen_device)
        self._model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = self._model.encode(
            texts,
            show_progress_bar=False,
            batch_size=settings.bge_batch_size,
        )
        return [list(map(float, e)) for e in embeddings]

    def embed_query(self, text: str) -> List[float]:
        embeddings = self._model.encode(
            [text],
            show_progress_bar=False,
            batch_size=1,
        )
        return list(map(float, embeddings[0]))


class DocumentStore:
    """Vector store backed by FAISS (cosine similarity)."""

    def __init__(
        self,
        collection_name: str = "document_qa",
    ):
        self.collection_name = collection_name
        self.embeddings = LocalSentenceTransformersEmbeddings(
            model_name=settings.bge_model_name,
            models_dir=settings.bge_models_dir,
            device=settings.bge_device,
        )
        self._docs: list[Document] = []
        self._index = None
        self._faiss_dir = Path(settings.faiss_dir)
        self._index_path = self._faiss_dir / "index.faiss"
        self._docs_path = self._faiss_dir / "docs.json"
        self._load()

    def add_documents(self, documents: list[Document]) -> list[str]:
        """Добавляет разбитые документы в хранилище. Возвращает идентификаторы."""
        texts = [d.page_content for d in documents]
        vectors = self.embeddings.embed_documents(texts) if texts else []
        self._ensure_index(vectors)
        start = len(self._docs)
        self._docs.extend(documents)
        if vectors:
            mat = _to_faiss_matrix(vectors)
            self._index.add(mat)
        self._save()
        return [str(i) for i in range(start, start + len(documents))]

    def similarity_search_with_scores(
        self, query: str, k: int | None = None
    ) -> list[tuple[Document, float]]:
        """Возвращает top-k фрагментов по cosine similarity (больше = лучше)."""
        k = k or settings.max_retrieved_chunks
        if not self._docs:
            return []
        q = self.embeddings.embed_query(query)
        qv = _to_faiss_matrix([q])
        scores, idxs = self._index.search(qv, min(k, len(self._docs)))
        results: list[tuple[Document, float]] = []
        for i, score in zip(idxs[0], scores[0]):
            if i < 0:
                continue
            results.append((self._docs[int(i)], float(score)))
        return results

    def clear(self) -> None:
        """Удаляет все документы из памяти."""
        self._docs = []
        self._index = None
        if self._index_path.exists():
            self._index_path.unlink()
        if self._docs_path.exists():
            self._docs_path.unlink()

    def _ensure_index(self, vectors: list[list[float]]) -> None:
        if self._index is not None:
            return
        if not vectors:
            return
        dim = len(vectors[0])
        self._index = faiss.IndexFlatIP(dim)

    def _save(self) -> None:
        self._faiss_dir.mkdir(parents=True, exist_ok=True)
        if self._index is not None:
            faiss.write_index(self._index, str(self._index_path))
        data = [{"page_content": d.page_content, "metadata": d.metadata} for d in self._docs]
        with open(self._docs_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    def _load(self) -> None:
        if self._index_path.exists() and self._docs_path.exists():
            self._index = faiss.read_index(str(self._index_path))
            with open(self._docs_path, encoding="utf-8") as f:
                data = json.load(f)
            self._docs = [Document(page_content=d["page_content"], metadata=d.get("metadata", {})) for d in data]


def _to_faiss_matrix(vectors: list[list[float]]):
    mat = np.array(vectors, dtype="float32")
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return mat / norms
