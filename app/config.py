"""
Configuration module for the RAG application.

All configuration is loaded from environment variables using python-dotenv
and validated via Pydantic BaseSettings. No values are hardcoded anywhere
in the codebase — every configurable parameter lives here.
"""

import logging
from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    Uses Pydantic BaseSettings for automatic type validation on startup.
    """

    # --- Groq LLM ---
    GROQ_API_KEY: str = ""

    # --- ChromaDB ---
    CHROMA_PERSIST_DIR: str = "./chroma_db"

    # --- Embedding model ---
    EMBED_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Chunking parameters ---
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50

    # --- Retrieval ---
    TOP_K: int = 5

    # --- LLM model ---
    LLM_MODEL: str = "llama-3.3-70b-versatile"

    # --- Logging ---
    LOG_LEVEL: str = "INFO"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        # Allow extra fields to be ignored rather than raising errors
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    """
    Singleton factory for Settings.

    Uses lru_cache so the .env file is read only once and the same
    Settings instance is reused across the entire application lifetime.
    """
    return Settings()


def setup_logging() -> None:
    """
    Configure the root logger with the level specified in LOG_LEVEL.
    Format: [TIMESTAMP] [LEVEL] [MODULE] message
    """
    settings = get_settings()
    log_level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)

    logging.basicConfig(
        level=log_level,
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
