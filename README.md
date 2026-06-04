# Lucas Agent

Automated RAG + agentic planning pipeline for Linear tickets.

When a ticket is created (or arrives via polling), lucas-agent:
1. Fetches the ticket from Linear
2. Routes it to the correct repo
3. Indexes the codebase with tree-sitter (DCI-style: function/class boundary chunking)
4. Retrieves the top-k most relevant code chunks via semantic embedding search
5. Sends ticket + RAG context to an LLM planning agent
6. Saves the plan as an artifact and posts it back to Linear

## Architecture

```
Linear Ticket
       │
       ▼
  [Router] ── tickets/ -> repos mapping
       │
       ▼
  [RAG Indexer] ── tree-sitter AST chunking + OpenAI embeddings
       │
       ▼
  [Retriever] ── top-k semantic search over code chunks
       │
       ▼
  [Planner] ── Anthropic/OpenAI LLM call (ticket + RAG context)
       │
       ▼
  [Output] ── plan.md saved + Linear comment posted
```

## Quick Start

```bash
# Install dependencies
pip install -e .

# Configure
cp .env.example .env
# Edit .env with your API keys

# Index a repo (first time only)
./scripts/run.sh index /path/to/repo

# Process a single ticket
./scripts/run.sh once FRO-154

# Start polling for new tickets every 5 minutes
./scripts/run.sh poll 300
```

## Project Structure

```
lucas-agent/
├── config/
│   └── repos.yaml              # Repo routing + worker settings
├── src/
│   ├── linear/
│   │   └── __init__.py         # Linear GraphQL client
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── indexer.py          # Tree-sitter DCI chunking + embeddings
│   │   └── retriever.py        # Semantic retrieval over indexed chunks
│   ├── planner/
│   │   └── agent.py            # LLM planning agent (Anthropic/OpenAI)
│   └── worker/
│       ├── __init__.py
│       ├── pipeline.py         # End-to-end ticket -> plan pipeline
│       └── poller.py           # CLI + polling loop
├── data/
│   ├── indices/                # Stored RAG indices (per repo)
│   └── runs/                   # Per-ticket artifacts (plan.md, plan.json)
├── scripts/
│   └── run.sh                  # Shell entrypoint
├── .env.example                # Environment template
└── pyproject.toml              # Dependencies
```

## Configuration

See `config/repos.yaml`. Add a new router entry for each repo:

```yaml
routers:
  - name: "my-repo"
    match:
      team_key: "MYT"
      issue_prefix: ["MYT"]
    repo_path: "/path/to/repo"
    language: "python"
    file_extensions: [".py", ".ts"]
    exclude_dirs: ["node_modules", ".git", "__pycache__"]
```

## RAG Indexing

The indexer uses tree-sitter for AST-aware chunking:

- **Python**: chunks by function/method boundaries, includes module docstrings
- **TypeScript/JS/Go/Rust**: uses tree-sitter to extract function/class definitions
- **Other**: falls back to blank-line-separated block chunking

Chunks are stored as:
```json
{
  "file_path": "app/api/v1/users/routes.py",
  "chunk_type": "function",
  "name": "list_users",
  "start_line": 12,
  "end_line": 45,
  "source": "def list_users(...)",
  "language": "python",
  "imports": ["fastapi", "sqlalchemy"],
  "docstring": ""
}
```

Embeddings are cached in the index file. Re-indexing skips already-embedded chunks.

## Extending

### Add a new LLM provider
Edit `src/planner/agent.py:_detect_provider()` and add the call path.

### Add a new file type
Add the extension → tree-sitter language mapping in `LANG_MAP` in `src/rag/indexer.py`.

### Add webhook support
Replace `src/worker/poller.py` polling with an HTTP endpoint (FastAPI/Flask) that calls `TicketPipeline.process_ticket()` on POST.

## Requirements

- Python 3.12+
- Linear API key
- OpenAI API key (embeddings)
- Anthropic or OpenAI API key (planning LLM)
- tree-sitter-languages (pip install) — optional but recommended for DCI indexing
