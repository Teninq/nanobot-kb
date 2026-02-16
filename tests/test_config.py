"""Tests for KBConfig environment variable bridging."""

import os

from nanobot_kb.config import KBConfig


def test_defaults():
    """Default values are set when no env vars are present."""
    # Clear any existing env vars that might interfere
    env_backup = {}
    for key in list(os.environ):
        if key.startswith("NANOBOT_KB_"):
            env_backup[key] = os.environ.pop(key)

    try:
        config = KBConfig()
        assert config.llm_model == "gpt-4o-mini"
        assert config.embedding_model == "text-embedding-3-large"
        assert config.embedding_dim == 3072
        assert config.parser == "mineru"
        assert config.parse_method == "auto"
        assert config.chunk_token_size == 1200
        assert config.chunk_overlap_token_size == 100
        assert config.max_async == 4
        assert config.kv_storage == "JsonKVStorage"
        assert config.vector_storage == "NanoVectorDBStorage"
        assert config.graph_storage == "NetworkXStorage"
    finally:
        os.environ.update(env_backup)


def test_env_override():
    """Environment variables override defaults."""
    overrides = {
        "NANOBOT_KB_LLM_MODEL": "claude-3-haiku-20240307",
        "NANOBOT_KB_EMBEDDING_DIM": "1536",
        "NANOBOT_KB_DATA_DIR": "/tmp/test-kb-data",
        "NANOBOT_KB_PARSER": "docling",
        "NANOBOT_KB_MAX_ASYNC": "8",
    }
    env_backup = {}
    for key in list(os.environ):
        if key.startswith("NANOBOT_KB_"):
            env_backup[key] = os.environ.pop(key)

    try:
        os.environ.update(overrides)
        config = KBConfig()
        assert config.llm_model == "claude-3-haiku-20240307"
        assert config.embedding_dim == 1536
        assert config.data_dir == "/tmp/test-kb-data"
        assert config.parser == "docling"
        assert config.max_async == 8
    finally:
        for key in overrides:
            os.environ.pop(key, None)
        os.environ.update(env_backup)


def test_effective_keys_fallback():
    """Vision and embedding keys fall back to LLM key."""
    env_backup = {}
    for key in list(os.environ):
        if key.startswith("NANOBOT_KB_"):
            env_backup[key] = os.environ.pop(key)

    try:
        os.environ["NANOBOT_KB_LLM_API_KEY"] = "sk-main"
        os.environ["NANOBOT_KB_LLM_API_BASE"] = "https://api.example.com"
        config = KBConfig()

        assert config.effective_vision_api_key == "sk-main"
        assert config.effective_vision_api_base == "https://api.example.com"
        assert config.effective_embedding_api_key == "sk-main"
        assert config.effective_embedding_api_base == "https://api.example.com"
    finally:
        os.environ.pop("NANOBOT_KB_LLM_API_KEY", None)
        os.environ.pop("NANOBOT_KB_LLM_API_BASE", None)
        os.environ.update(env_backup)


def test_effective_keys_explicit():
    """Explicit vision/embedding keys override LLM fallback."""
    env_backup = {}
    for key in list(os.environ):
        if key.startswith("NANOBOT_KB_"):
            env_backup[key] = os.environ.pop(key)

    try:
        os.environ["NANOBOT_KB_LLM_API_KEY"] = "sk-main"
        os.environ["NANOBOT_KB_VISION_API_KEY"] = "sk-vision"
        os.environ["NANOBOT_KB_EMBEDDING_API_KEY"] = "sk-embed"
        config = KBConfig()

        assert config.effective_vision_api_key == "sk-vision"
        assert config.effective_embedding_api_key == "sk-embed"
    finally:
        for key in ["NANOBOT_KB_LLM_API_KEY", "NANOBOT_KB_VISION_API_KEY",
                     "NANOBOT_KB_EMBEDDING_API_KEY"]:
            os.environ.pop(key, None)
        os.environ.update(env_backup)
