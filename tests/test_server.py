"""Tests for MCP server tool definitions and dispatch."""

import pytest

from nanobot_kb.server import list_tools, _dispatch
from unittest.mock import AsyncMock, MagicMock


async def test_list_tools_returns_eight():
    """Server exposes exactly 8 tools."""
    tools = await list_tools()
    assert len(tools) == 8
    names = {t.name for t in tools}
    assert names == {
        "kb_create", "kb_ingest", "kb_search", "kb_list",
        "kb_status", "kb_doc_list", "kb_doc_remove", "kb_delete",
    }


async def test_tool_schemas_have_required_fields():
    """Each tool schema has type=object and properties."""
    tools = await list_tools()
    for tool in tools:
        schema = tool.inputSchema
        assert schema["type"] == "object"
        assert "properties" in schema


async def test_dispatch_kb_create():
    manager = MagicMock()
    manager.create_kb = AsyncMock(return_value="created")
    result = await _dispatch(manager, "kb_create", {"name": "test", "description": "desc"})
    assert result == "created"
    manager.create_kb.assert_called_once_with("test", "desc")


async def test_dispatch_kb_search():
    manager = MagicMock()
    manager.search = AsyncMock(return_value="results")
    result = await _dispatch(manager, "kb_search", {
        "kb_name": "test", "query": "hello", "mode": "local", "top_k": 3
    })
    assert result == "results"
    manager.search.assert_called_once_with("test", "hello", mode="local", top_k=3)


async def test_dispatch_kb_list():
    manager = MagicMock()
    manager.list_kbs = AsyncMock(return_value="list")
    result = await _dispatch(manager, "kb_list", {})
    assert result == "list"


async def test_dispatch_kb_delete():
    manager = MagicMock()
    manager.delete_kb = AsyncMock(return_value="deleted")
    result = await _dispatch(manager, "kb_delete", {"kb_name": "x", "confirm": True})
    assert result == "deleted"
    manager.delete_kb.assert_called_once_with("x", confirm=True)


async def test_dispatch_unknown_tool():
    manager = MagicMock()
    result = await _dispatch(manager, "kb_nonexistent", {})
    assert "Unknown tool" in result


async def test_dispatch_kb_ingest():
    manager = MagicMock()
    manager.ingest = AsyncMock(return_value="ingested")
    result = await _dispatch(manager, "kb_ingest", {
        "kb_name": "test", "source": "/path", "metadata": {"tag": "v1"}
    })
    assert result == "ingested"
    manager.ingest.assert_called_once_with("test", "/path", {"tag": "v1"})


async def test_dispatch_kb_status():
    manager = MagicMock()
    manager.kb_status = AsyncMock(return_value="status info")
    result = await _dispatch(manager, "kb_status", {"kb_name": "test"})
    assert result == "status info"


async def test_dispatch_kb_doc_list():
    manager = MagicMock()
    manager.doc_list = AsyncMock(return_value="doc list")
    result = await _dispatch(manager, "kb_doc_list", {"kb_name": "test"})
    assert result == "doc list"


async def test_dispatch_kb_doc_remove():
    manager = MagicMock()
    manager.doc_remove = AsyncMock(return_value="removed")
    result = await _dispatch(manager, "kb_doc_remove", {
        "kb_name": "test", "doc_id": "doc_0001"
    })
    assert result == "removed"
    manager.doc_remove.assert_called_once_with("test", "doc_0001")
