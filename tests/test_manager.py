"""Tests for KnowledgeBaseManager — filesystem operations only (no RAG calls)."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from nanobot_kb.config import KBConfig
from nanobot_kb.manager import KnowledgeBaseManager


@pytest.fixture
def kb_dir(tmp_path):
    return tmp_path / "kb_data"


@pytest.fixture
def config(kb_dir):
    return KBConfig(
        data_dir=str(kb_dir),
        llm_api_key="test-key",
    )


@pytest.fixture
def manager(config):
    return KnowledgeBaseManager(config)


def _make_mock_rag():
    """Create a mock RAGAnything instance."""
    rag = AsyncMock()
    rag.aquery = AsyncMock(return_value="mock search result")
    rag.ainsert = AsyncMock()
    rag.process_document_complete = AsyncMock()
    rag.initialize_storages = AsyncMock()
    rag.lightrag = MagicMock()
    rag.lightrag.finalize_storages = AsyncMock()
    return rag


class TestCreateKB:
    async def test_create_new_kb(self, manager, kb_dir):
        mock_rag = _make_mock_rag()
        with patch.object(manager, "_create_rag_instance", return_value=mock_rag):
            result = await manager.create_kb("test-kb", "A test knowledge base")

        assert "created successfully" in result
        meta_file = kb_dir / "test-kb" / "meta.json"
        assert meta_file.exists()
        meta = json.loads(meta_file.read_text())
        assert meta["name"] == "test-kb"
        assert meta["description"] == "A test knowledge base"
        assert meta["doc_count"] == 0

    async def test_create_duplicate_kb(self, manager, kb_dir):
        # Pre-create KB directory with meta
        kb_path = kb_dir / "existing"
        kb_path.mkdir(parents=True)
        (kb_path / "meta.json").write_text('{"name":"existing"}')

        result = await manager.create_kb("existing")
        assert "already exists" in result


class TestListKBs:
    async def test_list_empty(self, manager, kb_dir):
        kb_dir.mkdir(parents=True, exist_ok=True)
        result = await manager.list_kbs()
        assert "No knowledge bases" in result

    async def test_list_with_kbs(self, manager, kb_dir):
        # Create two KB directories
        for name in ["kb-alpha", "kb-beta"]:
            d = kb_dir / name
            d.mkdir(parents=True)
            (d / "meta.json").write_text(json.dumps({
                "name": name,
                "description": f"Desc of {name}",
                "doc_count": 5,
                "created_at": "2025-01-01T00:00:00+00:00",
            }))

        result = await manager.list_kbs()
        assert "kb-alpha" in result
        assert "kb-beta" in result
        assert "5 docs" in result


class TestDeleteKB:
    async def test_delete_requires_confirm(self, manager, kb_dir):
        d = kb_dir / "to-delete"
        d.mkdir(parents=True)
        (d / "meta.json").write_text('{"name":"to-delete"}')

        result = await manager.delete_kb("to-delete", confirm=False)
        assert "confirm=true" in result
        assert d.exists()

    async def test_delete_confirmed(self, manager, kb_dir):
        d = kb_dir / "to-delete"
        d.mkdir(parents=True)
        (d / "meta.json").write_text('{"name":"to-delete"}')

        result = await manager.delete_kb("to-delete", confirm=True)
        assert "deleted" in result
        assert not d.exists()

    async def test_delete_not_found(self, manager):
        result = await manager.delete_kb("nonexistent", confirm=True)
        assert "not found" in result


class TestDocTracking:
    async def test_doc_list_empty(self, manager, kb_dir):
        d = kb_dir / "no-docs"
        d.mkdir(parents=True)
        result = await manager.doc_list("no-docs")
        assert "No documents" in result

    async def test_doc_list_with_docs(self, manager, kb_dir):
        d = kb_dir / "has-docs"
        d.mkdir(parents=True)
        (d / "documents.json").write_text(json.dumps([
            {"id": "doc_0001", "name": "paper.pdf", "ingested_at": "2025-01-01"},
            {"id": "doc_0002", "name": "notes.md", "ingested_at": "2025-01-02"},
        ]))

        result = await manager.doc_list("has-docs")
        assert "doc_0001" in result
        assert "paper.pdf" in result
        assert "doc_0002" in result

    async def test_doc_remove(self, manager, kb_dir):
        d = kb_dir / "remove-test"
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"name": "remove-test", "doc_count": 2}))
        (d / "documents.json").write_text(json.dumps([
            {"id": "doc_0001", "name": "a.txt"},
            {"id": "doc_0002", "name": "b.txt"},
        ]))

        result = await manager.doc_remove("remove-test", "doc_0001")
        assert "removed" in result

        docs = json.loads((d / "documents.json").read_text())
        assert len(docs) == 1
        assert docs[0]["id"] == "doc_0002"

    async def test_doc_remove_not_found(self, manager, kb_dir):
        d = kb_dir / "rm-nf"
        d.mkdir(parents=True)
        (d / "documents.json").write_text(json.dumps([
            {"id": "doc_0001", "name": "a.txt"},
        ]))

        result = await manager.doc_remove("rm-nf", "doc_9999")
        assert "not found" in result


class TestKBStatus:
    async def test_status_not_found(self, manager):
        result = await manager.kb_status("ghost")
        assert "not found" in result

    async def test_status_exists(self, manager, kb_dir):
        d = kb_dir / "status-test"
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({
            "name": "status-test",
            "description": "test",
            "doc_count": 3,
            "created_at": "2025-01-01",
        }))
        rag_dir = d / "rag_storage"
        rag_dir.mkdir()

        result = await manager.kb_status("status-test")
        info = json.loads(result)
        assert info["name"] == "status-test"
        assert info["doc_count"] == 3
        assert "storage_path" in info


class TestSearch:
    async def test_search_calls_aquery(self, manager, kb_dir):
        # Set up a KB with a mock instance
        d = kb_dir / "search-test"
        d.mkdir(parents=True)
        (d / "meta.json").write_text('{"name":"search-test"}')

        mock_rag = _make_mock_rag()
        manager._instances["search-test"] = mock_rag

        result = await manager.search("search-test", "test query", mode="hybrid", top_k=3)
        assert result == "mock search result"
        mock_rag.aquery.assert_called_once()

    async def test_search_kb_not_found(self, manager):
        with pytest.raises(ValueError, match="not found"):
            await manager.search("nonexistent", "query")


class TestIngest:
    async def test_ingest_text_file(self, manager, kb_dir, tmp_path):
        # Set up KB
        d = kb_dir / "ingest-test"
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"name": "ingest-test", "doc_count": 0}))

        mock_rag = _make_mock_rag()
        manager._instances["ingest-test"] = mock_rag

        # Create a text file
        txt = tmp_path / "sample.txt"
        txt.write_text("Hello world, this is test content.")

        result = await manager.ingest("ingest-test", str(txt))
        assert "Ingested 1 file" in result
        mock_rag.ainsert.assert_called_once()

        # Verify doc tracking
        docs = json.loads((d / "documents.json").read_text())
        assert len(docs) == 1
        assert docs[0]["name"] == "sample.txt"

    async def test_ingest_source_not_found(self, manager, kb_dir):
        d = kb_dir / "ingest-nf"
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"name": "ingest-nf", "doc_count": 0}))

        mock_rag = _make_mock_rag()
        manager._instances["ingest-nf"] = mock_rag

        result = await manager.ingest("ingest-nf", "/nonexistent/path")
        assert "not found" in result

    async def test_ingest_directory(self, manager, kb_dir, tmp_path):
        d = kb_dir / "ingest-dir"
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"name": "ingest-dir", "doc_count": 0}))

        mock_rag = _make_mock_rag()
        manager._instances["ingest-dir"] = mock_rag

        # Create a directory with files
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "a.md").write_text("Document A")
        (docs_dir / "b.txt").write_text("Document B")

        result = await manager.ingest("ingest-dir", str(docs_dir))
        assert "Ingested 2 file" in result
