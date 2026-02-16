"""MCP Server entry point for nanobot-kb (stdio mode, 8 tools)."""

from __future__ import annotations

import asyncio
import logging

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from nanobot_kb.config import KBConfig
from nanobot_kb.manager import KnowledgeBaseManager

logger = logging.getLogger("nanobot-kb")

app = Server("nanobot-kb")

_manager: KnowledgeBaseManager | None = None


def get_manager() -> KnowledgeBaseManager:
    global _manager
    if _manager is None:
        _manager = KnowledgeBaseManager(KBConfig())
    return _manager


# ── Tool definitions ────────────────────────────────────────────────


@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="kb_create",
            description="Create a new knowledge base.",
            inputSchema={
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Knowledge base name (alphanumeric, hyphens, underscores).",
                    },
                    "description": {
                        "type": "string",
                        "description": "Brief description of the knowledge base domain.",
                        "default": "",
                    },
                },
                "required": ["name"],
            },
        ),
        Tool(
            name="kb_ingest",
            description="Import documents into a knowledge base. Supports files and directories.",
            inputSchema={
                "type": "object",
                "properties": {
                    "kb_name": {
                        "type": "string",
                        "description": "Target knowledge base name.",
                    },
                    "source": {
                        "type": "string",
                        "description": "File or directory path to import.",
                    },
                    "metadata": {
                        "type": "object",
                        "description": "Optional metadata to associate with the import.",
                        "default": {},
                    },
                },
                "required": ["kb_name", "source"],
            },
        ),
        Tool(
            name="kb_search",
            description=(
                "Search a knowledge base. Modes: local (vector similarity), "
                "global (knowledge graph traversal), hybrid (recommended), "
                "naive (text matching), mix (auto-select)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "kb_name": {
                        "type": "string",
                        "description": "Knowledge base to search.",
                    },
                    "query": {
                        "type": "string",
                        "description": "Search query.",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["local", "global", "hybrid", "naive", "mix"],
                        "description": "Retrieval mode.",
                        "default": "hybrid",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return.",
                        "default": 5,
                    },
                },
                "required": ["kb_name", "query"],
            },
        ),
        Tool(
            name="kb_list",
            description="List all available knowledge bases.",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="kb_status",
            description="Get detailed status of a knowledge base.",
            inputSchema={
                "type": "object",
                "properties": {
                    "kb_name": {
                        "type": "string",
                        "description": "Knowledge base name.",
                    },
                },
                "required": ["kb_name"],
            },
        ),
        Tool(
            name="kb_doc_list",
            description="List documents in a knowledge base.",
            inputSchema={
                "type": "object",
                "properties": {
                    "kb_name": {
                        "type": "string",
                        "description": "Knowledge base name.",
                    },
                },
                "required": ["kb_name"],
            },
        ),
        Tool(
            name="kb_doc_remove",
            description="Remove a document from a knowledge base by its ID.",
            inputSchema={
                "type": "object",
                "properties": {
                    "kb_name": {
                        "type": "string",
                        "description": "Knowledge base name.",
                    },
                    "doc_id": {
                        "type": "string",
                        "description": "Document ID to remove.",
                    },
                },
                "required": ["kb_name", "doc_id"],
            },
        ),
        Tool(
            name="kb_delete",
            description="Delete a knowledge base and all its data. Requires confirm=true.",
            inputSchema={
                "type": "object",
                "properties": {
                    "kb_name": {
                        "type": "string",
                        "description": "Knowledge base name to delete.",
                    },
                    "confirm": {
                        "type": "boolean",
                        "description": "Must be true to confirm deletion.",
                        "default": False,
                    },
                },
                "required": ["kb_name"],
            },
        ),
    ]


# ── Tool dispatch ───────────────────────────────────────────────────


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    manager = get_manager()
    try:
        result = await _dispatch(manager, name, arguments)
    except Exception as exc:
        logger.exception("Tool %s failed", name)
        result = f"Error: {exc}"

    return [TextContent(type="text", text=result)]


async def _dispatch(manager: KnowledgeBaseManager, name: str, args: dict) -> str:
    match name:
        case "kb_create":
            return await manager.create_kb(args["name"], args.get("description", ""))
        case "kb_ingest":
            return await manager.ingest(
                args["kb_name"], args["source"], args.get("metadata")
            )
        case "kb_search":
            return await manager.search(
                args["kb_name"],
                args["query"],
                mode=args.get("mode", "hybrid"),
                top_k=args.get("top_k", 5),
            )
        case "kb_list":
            return await manager.list_kbs()
        case "kb_status":
            return await manager.kb_status(args["kb_name"])
        case "kb_doc_list":
            return await manager.doc_list(args["kb_name"])
        case "kb_doc_remove":
            return await manager.doc_remove(args["kb_name"], args["doc_id"])
        case "kb_delete":
            return await manager.delete_kb(
                args["kb_name"], confirm=args.get("confirm", False)
            )
        case _:
            return f"Unknown tool: {name}"


# ── Entry point ─────────────────────────────────────────────────────


async def _run() -> None:
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(name)s %(levelname)s %(message)s")
    asyncio.run(_run())


if __name__ == "__main__":
    main()
