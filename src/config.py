"""Конфигурация приложения через переменные окружения."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openrouter_api_key: str = ""
    openrouter_url: str = ""  # Optional base URL for OpenRouter/OpenAI-compatible proxy
    llm_model: str = "gpt-4o-mini"
    vision_model: str = "google/gemma-3-27b-it"
    bge_model_name: str = "BAAI/bge-m3"  # model id or folder name for local BGE
    bge_models_dir: str = "./data/models"  # directory where downloaded models are stored
    bge_device: str = "auto"
    bge_batch_size: int = 32
    faiss_dir: str = "./data/faiss"
    ocr_enabled: bool = True
    ocr_lang: str = "rus+eng"
    ocr_min_text_chars: int = 30
    ocr_max_pages: int = 5
    max_retrieved_chunks: int = 5
    chunk_size: int = 1000
    chunk_overlap: int = 200
    vision_min_text_chars: int = 30
    vision_max_pages: int = 5


settings = Settings()
