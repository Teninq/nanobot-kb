# nanobot-kb

Pluggable knowledge base for [nanobot](https://github.com/HKUDS/nanobot), powered by [RAG-Anything](https://github.com/HKUDS/RAG-Anything) + [LightRAG](https://github.com/HKUDS/LightRAG).

Turn your nanobot into a domain expert by importing professional documents. Provides knowledge graph-enhanced retrieval with multimodal document parsing.

## Features

- 📚 **Knowledge Graph RAG**: Entities and relations extracted by LLM, stored as a graph
- 🔍 **5 Retrieval Modes**: local (vector), global (graph), hybrid (both), naive (text), mix (auto)
- 📄 **Multimodal Parsing**: PDF, DOCX, images, tables, equations via MinerU/Docling
- 🔌 **Zero Core Impact**: Runs as a separate MCP Server — install only when needed
- 🏗️ **Multi-KB Management**: Each knowledge base is an independent RAGAnything instance

## Installation

```bash
# Core (RAG-Anything + LightRAG)
pip install nanobot-kb

# With MinerU PDF parsing (recommended)
pip install nanobot-kb[mineru]

# With all features (MinerU + PostgreSQL + Neo4j)
pip install nanobot-kb[all]
```

## Configuration

Add to your nanobot `~/.nanobot/config.json`:

```json
{
  "tools": {
    "mcpServers": {
      "kb": {
        "command": "nanobot-kb",
        "env": {
          "NANOBOT_KB_LLM_MODEL": "gpt-4o-mini",
          "NANOBOT_KB_LLM_API_KEY": "sk-...",
          "NANOBOT_KB_EMBEDDING_MODEL": "text-embedding-3-large",
          "NANOBOT_KB_EMBEDDING_DIM": "3072"
        }
      }
    }
  }
}
```

### Environment Variables

All configuration is via `NANOBOT_KB_*` environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `NANOBOT_KB_DATA_DIR` | `~/.nanobot/kb/data` | Storage location |
| `NANOBOT_KB_LLM_MODEL` | `gpt-4o-mini` | LLM for entity extraction |
| `NANOBOT_KB_LLM_API_KEY` | — | LLM API key |
| `NANOBOT_KB_LLM_API_BASE` | — | Custom API endpoint (optional) |
| `NANOBOT_KB_VISION_MODEL` | `gpt-4o` | Vision LLM for images/tables |
| `NANOBOT_KB_VISION_API_KEY` | — | Falls back to LLM key if not set |
| `NANOBOT_KB_EMBEDDING_MODEL` | `text-embedding-3-large` | Embedding model |
| `NANOBOT_KB_EMBEDDING_DIM` | `3072` | Embedding dimensions |
| `NANOBOT_KB_PARSER` | `mineru` | Document parser (`mineru` or `docling`) |
| `NANOBOT_KB_CHUNK_TOKEN_SIZE` | `1200` | Chunk size for text splitting |
| `NANOBOT_KB_MAX_ASYNC` | `4` | Concurrent LLM requests |

## Usage

Once configured, just talk to nanobot:

```bash
# Create a knowledge base
nanobot agent -m "Create a knowledge base called medical for clinical guidelines"

# Import documents
nanobot agent -m "Import ~/medical-papers/ into medical knowledge base"

# Query with knowledge graph enhancement
nanobot agent -m "What are the contraindications for metformin?"
```

The agent will automatically:
1. Search the `medical` knowledge base using hybrid retrieval (vector + graph)
2. Extract relevant entities and traverse the knowledge graph
3. Provide an answer with source citations

## How It Works

1. **Document Import**: Parse files → extract text, images, tables, equations
2. **Knowledge Graph Construction**: LLM extracts entities and relations → build graph
3. **Vector Indexing**: Generate embeddings for all content chunks
4. **Query**: Multi-mode retrieval combines vector similarity + graph traversal

### Retrieval Modes

- **local**: Vector similarity on document chunks (best for detail questions)
- **global**: Knowledge graph traversal (best for comprehensive/conceptual questions)
- **hybrid**: Both local + global (recommended default)
- **naive**: Direct text matching (best for exact keywords)
- **mix**: Automatically selects optimal strategy

## MCP Tools

The server exposes 8 tools via MCP:

| Tool | Description |
|------|-------------|
| `kb_create` | Create a new knowledge base |
| `kb_ingest` | Import documents (file or directory) |
| `kb_search` | Search with specified mode and top_k |
| `kb_list` | List all knowledge bases |
| `kb_status` | Get detailed KB status |
| `kb_doc_list` | List documents in a KB |
| `kb_doc_remove` | Remove a document by ID |
| `kb_delete` | Delete a knowledge base (requires confirm=true) |

## Architecture

```
nanobot-kb/
├── nanobot_kb/
│   ├── server.py       # MCP Server entry (stdio, 8 tools)
│   ├── config.py       # KBConfig (env vars → RAGAnything config)
│   ├── manager.py      # KnowledgeBaseManager (multi-KB, each = RAGAnything instance)
│   └── providers.py    # LLM/embedding function factories
└── tests/              # 35 tests covering config, manager, server, integration
```

Each knowledge base is stored in:
```
~/.nanobot/kb/data/{kb-name}/
├── meta.json           # KB metadata (name, description, doc_count)
├── documents.json      # Document tracking
├── parser_output/      # MinerU/Docling parse cache
└── rag_storage/        # LightRAG working_dir
    ├── graph_chunk_entity_relation.graphml  # Knowledge graph
    ├── kv_store_*.json                      # Key-value storage
    └── vdb_*.json                            # Vector database
```

## Development

```bash
# Install in dev mode
pip install -e .
pip install -e ".[dev]"

# Run tests
pytest tests/

# Run MCP server directly
nanobot-kb
```

## Links

- [nanobot](https://github.com/HKUDS/nanobot) — Ultra-lightweight AI assistant framework
- [RAG-Anything](https://github.com/HKUDS/RAG-Anything) — All-in-One RAG system with multimodal parsing
- [LightRAG](https://github.com/HKUDS/LightRAG) — Fast retrieval-augmented generation with knowledge graphs

## License

MIT
