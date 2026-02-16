"""Configuration: environment variables -> KBConfig dataclass."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(key: str, default: str = "") -> str:
    return os.environ.get(f"NANOBOT_KB_{key}", default)


def _env_int(key: str, default: int) -> int:
    val = os.environ.get(f"NANOBOT_KB_{key}")
    return int(val) if val else default


@dataclass
class KBConfig:
    """Knowledge base configuration, populated from NANOBOT_KB_* environment variables."""

    # Data storage
    data_dir: str = field(default_factory=lambda: _env("DATA_DIR", "~/.nanobot/kb/data"))

    # Document parser (RAG-Anything)
    parser: str = field(default_factory=lambda: _env("PARSER", "mineru"))
    parse_method: str = field(default_factory=lambda: _env("PARSE_METHOD", "auto"))

    # LLM (for knowledge graph entity extraction + query generation)
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gpt-4o-mini"))
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY"))
    llm_api_base: str = field(default_factory=lambda: _env("LLM_API_BASE"))

    # Vision LLM (for image/table understanding)
    vision_model: str = field(default_factory=lambda: _env("VISION_MODEL", "gpt-4o"))
    vision_api_key: str = field(default_factory=lambda: _env("VISION_API_KEY"))
    vision_api_base: str = field(default_factory=lambda: _env("VISION_API_BASE"))

    # Embedding
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "text-embedding-3-large")
    )
    embedding_dim: int = field(default_factory=lambda: _env_int("EMBEDDING_DIM", 3072))
    embedding_api_key: str = field(default_factory=lambda: _env("EMBEDDING_API_KEY"))
    embedding_api_base: str = field(default_factory=lambda: _env("EMBEDDING_API_BASE"))

    # LightRAG parameters
    chunk_token_size: int = field(default_factory=lambda: _env_int("CHUNK_TOKEN_SIZE", 1200))
    chunk_overlap_token_size: int = field(
        default_factory=lambda: _env_int("CHUNK_OVERLAP_TOKEN_SIZE", 100)
    )
    max_async: int = field(default_factory=lambda: _env_int("MAX_ASYNC", 4))
    embedding_batch_num: int = field(
        default_factory=lambda: _env_int("EMBEDDING_BATCH_NUM", 32)
    )

    # Storage backends (LightRAG built-in)
    kv_storage: str = field(default_factory=lambda: _env("KV_STORAGE", "JsonKVStorage"))
    vector_storage: str = field(
        default_factory=lambda: _env("VECTOR_STORAGE", "NanoVectorDBStorage")
    )
    graph_storage: str = field(default_factory=lambda: _env("GRAPH_STORAGE", "NetworkXStorage"))
    doc_status_storage: str = field(
        default_factory=lambda: _env("DOC_STATUS_STORAGE", "JsonDocStatusStorage")
    )

    @property
    def effective_vision_api_key(self) -> str:
        return self.vision_api_key or self.llm_api_key

    @property
    def effective_vision_api_base(self) -> str:
        return self.vision_api_base or self.llm_api_base

    @property
    def effective_embedding_api_key(self) -> str:
        return self.embedding_api_key or self.llm_api_key

    @property
    def effective_embedding_api_base(self) -> str:
        return self.embedding_api_base or self.llm_api_base
