"""KnowledgeBaseManager: multi-KB management, each KB = a RAGAnything instance."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lightrag import QueryParam
from lightrag.kg.shared_storage import initialize_pipeline_status
from raganything import RAGAnything, RAGAnythingConfig

from nanobot_kb.config import KBConfig
from nanobot_kb.providers import make_embedding_func, make_llm_func, make_vision_func

logger = logging.getLogger("nanobot-kb")

# File extensions that can be parsed by RAG-Anything document parser
PARSEABLE_EXTENSIONS = {
    ".pdf", ".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls", ".html", ".htm",
}
# Extensions treated as plain text (ingested via ainsert)
TEXT_EXTENSIONS = {".md", ".txt", ".rst", ".csv", ".json", ".xml", ".yaml", ".yml"}


class KnowledgeBaseManager:
    """Manages multiple knowledge bases. Each KB is an independent RAGAnything instance."""

    def __init__(self, config: KBConfig):
        self.config = config
        self.data_dir = Path(config.data_dir).expanduser()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._instances: dict[str, RAGAnything] = {}

    # ── public API ──────────────────────────────────────────────────

    async def create_kb(self, name: str, description: str = "") -> str:
        """Create a new knowledge base."""
        kb_dir = self.data_dir / name
        if kb_dir.exists() and (kb_dir / "meta.json").exists():
            return f"Knowledge base '{name}' already exists."

        kb_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "name": name,
            "description": description,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "doc_count": 0,
        }
        (kb_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        # Initialize RAGAnything instance + storages
        rag = await self._create_rag_instance(kb_dir)
        self._instances[name] = rag

        return f"Knowledge base '{name}' created successfully."

    async def ingest(self, kb_name: str, source: str, metadata: dict | None = None) -> str:
        """Import documents into a knowledge base.

        ``source`` can be a file path or directory. Text files are inserted
        via ``rag.ainsert``; rich documents (PDF, DOCX, etc.) use
        ``rag.process_document_complete`` when RAG-Anything parsing is
        available.
        """
        rag = await self._get_instance(kb_name)
        source_path = Path(source).expanduser().resolve()

        if not source_path.exists():
            return f"Source not found: {source}"

        files: list[Path] = []
        if source_path.is_dir():
            files = [f for f in source_path.rglob("*") if f.is_file()]
        else:
            files = [source_path]

        if not files:
            return f"No files found in: {source}"

        ingested = 0
        errors: list[str] = []
        for f in files:
            try:
                await self._ingest_file(rag, kb_name, f)
                ingested += 1
            except Exception as exc:
                logger.warning("Failed to ingest %s: %s", f, exc)
                errors.append(f"{f.name}: {exc}")

        # Update doc_count in meta
        meta = self._read_meta(kb_name)
        meta["doc_count"] = meta.get("doc_count", 0) + ingested
        self._write_meta(kb_name, meta)

        parts = [f"Ingested {ingested} file(s) into '{kb_name}'."]
        if errors:
            parts.append(f"Errors ({len(errors)}): " + "; ".join(errors[:5]))
        return " ".join(parts)

    async def search(
        self,
        kb_name: str,
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
    ) -> str:
        """Search a knowledge base using LightRAG retrieval."""
        rag = await self._get_instance(kb_name)
        result = await rag.aquery(query, param=QueryParam(mode=mode, top_k=top_k))
        return result if result else "(no results)"

    async def list_kbs(self) -> str:
        """List all knowledge bases."""
        kbs: list[dict[str, Any]] = []
        if not self.data_dir.exists():
            return json.dumps(kbs)

        for d in sorted(self.data_dir.iterdir()):
            meta_file = d / "meta.json"
            if d.is_dir() and meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                kbs.append(meta)

        if not kbs:
            return "No knowledge bases found."

        lines = []
        for kb in kbs:
            lines.append(
                f"- {kb['name']}: {kb.get('description', '')} "
                f"({kb.get('doc_count', 0)} docs, created {kb.get('created_at', 'N/A')})"
            )
        return "\n".join(lines)

    async def kb_status(self, kb_name: str) -> str:
        """Get detailed status of a knowledge base."""
        meta = self._read_meta(kb_name)
        if not meta:
            return f"Knowledge base '{kb_name}' not found."

        kb_dir = self.data_dir / kb_name
        rag_dir = kb_dir / "rag_storage"

        # Check for knowledge graph file
        graph_file = rag_dir / "graph_chunk_entity_relation.graphml"
        has_graph = graph_file.exists()
        graph_size = graph_file.stat().st_size if has_graph else 0

        info = {
            **meta,
            "storage_path": str(kb_dir),
            "has_knowledge_graph": has_graph,
            "graph_size_bytes": graph_size,
        }
        return json.dumps(info, indent=2)

    async def doc_list(self, kb_name: str) -> str:
        """List documents tracked for a knowledge base."""
        kb_dir = self.data_dir / kb_name
        docs_file = kb_dir / "documents.json"
        if not docs_file.exists():
            return f"No documents tracked for '{kb_name}'."

        docs = json.loads(docs_file.read_text(encoding="utf-8"))
        if not docs:
            return f"No documents in '{kb_name}'."

        lines = []
        for doc in docs:
            lines.append(
                f"- [{doc.get('id', 'N/A')}] {doc.get('name', 'unknown')} "
                f"(ingested {doc.get('ingested_at', 'N/A')})"
            )
        return "\n".join(lines)

    async def doc_remove(self, kb_name: str, doc_id: str) -> str:
        """Remove a document from a knowledge base by ID.

        Note: This removes the document record. Full re-indexing of the
        RAG storage may be needed for complete removal from the knowledge graph.
        """
        kb_dir = self.data_dir / kb_name
        docs_file = kb_dir / "documents.json"
        if not docs_file.exists():
            return f"No documents tracked for '{kb_name}'."

        docs = json.loads(docs_file.read_text(encoding="utf-8"))
        new_docs = [d for d in docs if d.get("id") != doc_id]

        if len(new_docs) == len(docs):
            return f"Document '{doc_id}' not found in '{kb_name}'."

        docs_file.write_text(json.dumps(new_docs, indent=2), encoding="utf-8")

        meta = self._read_meta(kb_name)
        meta["doc_count"] = len(new_docs)
        self._write_meta(kb_name, meta)

        return f"Document '{doc_id}' removed from '{kb_name}'. Note: knowledge graph may retain extracted entities until re-indexing."

    async def delete_kb(self, kb_name: str, confirm: bool = False) -> str:
        """Delete a knowledge base entirely."""
        if not confirm:
            return (
                f"To delete '{kb_name}', call with confirm=true. "
                "This permanently removes all data and cannot be undone."
            )

        kb_dir = self.data_dir / kb_name
        if not kb_dir.exists():
            return f"Knowledge base '{kb_name}' not found."

        # Close instance if loaded
        if kb_name in self._instances:
            try:
                await self._instances[kb_name].lightrag.finalize_storages()
            except Exception:
                pass
            del self._instances[kb_name]

        # Remove directory tree
        import shutil

        shutil.rmtree(kb_dir)
        return f"Knowledge base '{kb_name}' deleted."

    # ── private helpers ─────────────────────────────────────────────

    async def _create_rag_instance(self, kb_dir: Path) -> RAGAnything:
        """Create and initialize a new RAGAnything instance for a KB."""
        rag_dir = kb_dir / "rag_storage"
        rag_dir.mkdir(parents=True, exist_ok=True)

        config = RAGAnythingConfig(
            working_dir=str(rag_dir),
            parser=self.config.parser,
            parse_method=self.config.parse_method,
            enable_image_processing=True,
            enable_table_processing=True,
            enable_equation_processing=True,
        )

        rag = RAGAnything(
            config=config,
            llm_model_func=make_llm_func(
                self.config.llm_model,
                self.config.llm_api_key,
                self.config.llm_api_base or None,
            ),
            vision_model_func=make_vision_func(
                self.config.vision_model,
                self.config.effective_vision_api_key,
                self.config.effective_vision_api_base or None,
            ),
            embedding_func=make_embedding_func(
                self.config.embedding_model,
                self.config.effective_embedding_api_key,
                self.config.effective_embedding_api_base or None,
                dim=self.config.embedding_dim,
            ),
        )

        await rag.initialize_storages()
        await initialize_pipeline_status()
        return rag

    async def _get_instance(self, name: str) -> RAGAnything:
        """Get or lazy-load a RAGAnything instance by KB name."""
        if name not in self._instances:
            kb_dir = self.data_dir / name
            if not kb_dir.exists() or not (kb_dir / "meta.json").exists():
                raise ValueError(f"Knowledge base '{name}' not found.")
            self._instances[name] = await self._create_rag_instance(kb_dir)
        return self._instances[name]

    async def _ingest_file(self, rag: RAGAnything, kb_name: str, file_path: Path) -> None:
        """Ingest a single file into a RAGAnything instance."""
        suffix = file_path.suffix.lower()
        kb_dir = self.data_dir / kb_name

        if suffix in PARSEABLE_EXTENSIONS:
            output_dir = kb_dir / "parser_output"
            output_dir.mkdir(parents=True, exist_ok=True)
            await rag.process_document_complete(
                file_path=str(file_path),
                output_dir=str(output_dir),
            )
        elif suffix in TEXT_EXTENSIONS or suffix == "":
            text = file_path.read_text(encoding="utf-8", errors="replace")
            if text.strip():
                await rag.ainsert(text)
        else:
            # Try reading as text; fall back to skipping
            try:
                text = file_path.read_text(encoding="utf-8", errors="replace")
                if text.strip():
                    await rag.ainsert(text)
            except Exception:
                raise ValueError(f"Unsupported file type: {suffix}")

        # Track the document
        self._track_document(kb_name, file_path)

    def _track_document(self, kb_name: str, file_path: Path) -> None:
        """Record a document in the KB's documents.json."""
        kb_dir = self.data_dir / kb_name
        docs_file = kb_dir / "documents.json"

        docs: list[dict[str, Any]] = []
        if docs_file.exists():
            docs = json.loads(docs_file.read_text(encoding="utf-8"))

        doc_id = f"doc_{len(docs) + 1:04d}"
        docs.append(
            {
                "id": doc_id,
                "name": file_path.name,
                "path": str(file_path),
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        docs_file.write_text(json.dumps(docs, indent=2), encoding="utf-8")

    def _read_meta(self, kb_name: str) -> dict[str, Any]:
        meta_file = self.data_dir / kb_name / "meta.json"
        if not meta_file.exists():
            return {}
        return json.loads(meta_file.read_text(encoding="utf-8"))

    def _write_meta(self, kb_name: str, meta: dict[str, Any]) -> None:
        meta_file = self.data_dir / kb_name / "meta.json"
        meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
