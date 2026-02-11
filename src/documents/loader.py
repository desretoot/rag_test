"""
Document loading for text and image sources (PDF/TXT/MD/PNG/JPG).

Uses PyPDF for standard PDF extraction with Unstructured as a fallback.
For image files (and optionally scanned PDF pages), uses OCR.
"""
from pathlib import Path
from typing import Iterator

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredPDFLoader
from pydantic import BaseModel

from src.config import settings


class DocumentInput(BaseModel):
    """Input for document ingestion: file path or raw content."""

    path: str | None = None
    content: str | None = None
    filename: str | None = None

    def is_path(self) -> bool:
        return self.path is not None and self.path.strip() != ""


def _load_pdf(path: Path) -> list[Document]:
    """Load PDF via PyPDF; fallback to Unstructured for tricky PDFs."""
    try:
        loader = PyPDFLoader(str(path))
        docs = loader.load()
    except Exception:
        try:
            loader = UnstructuredPDFLoader(str(path))
            docs = loader.load()
        except Exception:
            raise ValueError(f"Failed to load PDF: {path}") from None
    for d in docs:
        d.metadata["source"] = path.name
        d.metadata["source_path"] = str(path)
        d.metadata["filename"] = path.name
    # Optional: for scanned pages with little text, try OCR on page images
    try:
        from pdf2image import convert_from_path
    except Exception:
        return docs
    try:
        pages = convert_from_path(str(path))
    except Exception:
        return docs
    extra_docs: list[Document] = []
    used = 0
    for i, page in enumerate(pages, 1):
        if used >= settings.vision_max_pages:
            break
        text_len = len((docs[i - 1].page_content or "").strip()) if i - 1 < len(docs) else 0
        if text_len >= settings.vision_min_text_chars:
            continue
        img_text = _extract_image_text(page, f"{path.name}#page-{i}")
        if img_text:
            extra_docs.append(
                Document(
                    page_content=f"[Image page {i}]\n{img_text}",
                    metadata={
                        "source": path.name,
                        "source_path": str(path),
                        "filename": path.name,
                        "page": i,
                    },
                )
            )
            used += 1
    return docs + extra_docs


def _load_text(path: Path) -> list[Document]:
    """Load plain text/markdown."""
    loader = TextLoader(str(path), encoding="utf-8", autodetect_encoding=True)
    docs = loader.load()
    for d in docs:
        d.metadata["source"] = path.name
        d.metadata["source_path"] = str(path)
        d.metadata["filename"] = path.name
    return docs


def _load_from_path(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix in (".txt", ".md", ".text"):
        return _load_text(path)
    if suffix in (".png", ".jpg", ".jpeg"):
        text = _extract_image_text(path, path.name)
        if not text:
            raise ValueError(f"OCR did not extract text from image: {path.name}")
        return [
            Document(
                page_content=f"[Image: {path.name}]\n{text}",
                metadata={
                    "source": path.name,
                    "source_path": str(path),
                    "filename": path.name,
                    "page": None,
                },
            )
        ]
    raise ValueError(f"Unsupported file type: {suffix}. Use .pdf, .txt, .md")


def load_documents(inputs: list[DocumentInput]) -> Iterator[Document]:
    """
    Load documents from file paths or raw content.
    Returns LangChain Document objects with source metadata for citations.
    """
    for inp in inputs:
        if inp.is_path():
            path = Path(inp.path)
            if not path.exists():
                raise FileNotFoundError(f"Document not found: {path}")
            for doc in _load_from_path(path):
                yield doc
        elif inp.content:
            name = inp.filename or "document.txt"
            yield Document(
                page_content=inp.content,
                metadata={"source": name, "filename": name},
            )
        else:
            raise ValueError("Each document must have a path or content.")


def _extract_image_text(image, name: str) -> str:
    if not settings.ocr_enabled:
        return ""
    text = _ocr_image(image, name)
    if text:
        return text
    return ""


def _ocr_image(image, name: str) -> str:
    try:
        import pytesseract
    except Exception:
        return ""
    if isinstance(image, Path):
        try:
            from PIL import Image
        except Exception:
            return ""
        img = Image.open(image)
    else:
        img = image
    try:
        text = pytesseract.image_to_string(img, lang=settings.ocr_lang)
    except Exception:
        return ""
    cleaned = " ".join(text.split())
    if len(cleaned) < settings.ocr_min_text_chars:
        return ""
    return cleaned
