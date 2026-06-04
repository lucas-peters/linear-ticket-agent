# Linear Ticket Agent

Automated RAG + DCI planning pipeline for Linear tickets. When an issue is created or updated, linear-ticket-agent receives it via webhook, retrieves the most relevant code from the right codebase, and posts a concrete implementation plan back as a Linear comment.

## How it works — full request lifecycle

### Phase 1 — HTTP in

Linear POSTs to the public webhook URL. Tailscale Funnel receives it and proxies it to uvicorn on `127.0.0.1:8000`.

**Signature check**
The raw request body and the `X-Signature` header are passed to `verify_linear_signature()`. It recomputes `sha256=HMAC(LINEAR_WEBHOOK_SECRET, raw_body)` and does a constant-time compare against the header. If that fails → 401, done.

**Filter by action**
Only `action: "create"` or `action: "update"` continue. Anything else (label changes, comment events, etc.) gets an `{"status": "ignored"}` response and stops here.

**Router lookup**
`config.route()` reads `repos.yaml` and matches the issue to a repo. Priority:
1. Exact `project.name` match against each router's `match.project_name` (e.g. `"Juno"`)
2. Team key prefix match (e.g. issue identifier starts with `"FRO"`)
3. Issue prefix match

If nothing matches → `{"status": "no_router"}` and stops.

**Enqueue and respond immediately**
A job is put onto an `asyncio.Queue` and the HTTP handler returns `{"status": "queued", "job_id": "..."}` right away. Linear gets its 200 in milliseconds and won't time out or retry.

---

### Phase 2 — Background worker

At startup, `_WorkerPool` spawns 2 concurrent asyncio tasks that sit in a `while True` loop waiting on the queue. One picks up the job.

**Cooldown check**: if the same issue was processed less than 120 seconds ago it's skipped — this guards against Linear's retry behaviour.

The pipeline runs in a thread pool via `asyncio.to_thread()` so it doesn't block the event loop during slow HTTP calls to Linear and the LLM.

---

### Phase 3 — Pipeline (5 steps)

**[1/5] Fetch the full ticket from Linear**
`LinearClient.get_issue()` makes a GraphQL query to `api.linear.app` using `LINEAR_API_KEY`. It fetches the full issue: title, description, URL, state, project, assignee, labels, and existing comments. The webhook payload is partial — this is the authoritative data.

**[2/5] Route again with full ticket data**
`config.route()` is called a second time now that the complete ticket is available, so project name matching is maximally accurate.

**[3/5] Index the repo (or load cache)**
`index_repo()` computes a hash of the repo based on file count and latest mtime. If a matching index already exists in `data/indices/`, it loads from disk — the normal fast path since repos are pre-embedded. If the repo has changed, it re-chunks all source files by AST boundaries (Python) or blank-line blocks (TS/JS fallback) and rebuilds the dependency graph.

If no chunks have embeddings, `embed_chunks()` calls the Qwen3-Embedding model in batches of 64 and saves the result back to disk.

**[4/5] DCI retrieval**
`CodebaseRetriever` runs two passes:

- **Semantic search** — embeds the ticket title + description as a query vector, does cosine similarity across all chunk embeddings, returns top-12 chunks.
- **Graph expansion** — takes the file paths of those top-12 chunks, looks them up in the dependency graph, and fetches chunks from their 1-hop neighbours (files they import, or files that import them). These get a fixed relevance score of 0.6 and a label like `"neighbor:calls"` or `"neighbor:imports"`.

Both sets are merged, deduped by file + line range, and sorted by score. The result is formatted as a markdown context block with two sections: `## Semantically Relevant Code` and `## Dependency Context (DCI)`.

**[5/5] Plan with the LLM**
`PlanningAgent.plan()` first does a fast risk pre-check — if the ticket text contains any of ~20 high-risk terms (`auth`, `migration`, `billing`, `payment`, etc.), it immediately returns a `blocked` plan without touching the LLM.

Otherwise it builds a prompt from the ticket details + DCI context (capped at 3000 chars to fit the local model's context window) and sends it to Step-3.7-Flash via streaming. It extracts a fenced ` ```json ` block from the response to populate the structured plan fields: `status`, `files_to_change`, `steps`, `risks`, `validation`.

The plan is saved to `data/runs/{issue-key}/plan.md` and `plan.json`.

---

### Phase 4 — Post back to Linear

| Plan status | What gets posted |
|---|---|
| `ready` | Full markdown plan as a comment on the issue |
| `needs_info` | Full markdown plan with open questions |
| `human_required` | Full markdown plan flagged for review |
| `blocked` | Short notice listing which high-risk terms triggered it |

Posted via `LinearClient.post_comment()` — a GraphQL `commentCreate` mutation.

---

## Architecture

```
Linear Webhook
      │  POST /webhook/linear
      ▼
[Tailscale Funnel] ── public HTTPS → 127.0.0.1:8000
      │
      ▼
[webhook.py] ── signature verify → filter → route → enqueue → 200 OK
      │
      │  asyncio.Queue (in-memory, concurrency=2)
      ▼
[pipeline.py: TicketPipeline]
      │
      ├─[1] LinearClient.get_issue()       GraphQL fetch
      ├─[2] config.route()                 repos.yaml match
      ├─[3] index_repo()                   load/rebuild AST index + dep graph
      ├─[4] CodebaseRetriever.retrieve()   semantic search + graph expansion (DCI)
      └─[5] PlanningAgent.plan()           LLM → structured plan → Linear comment
```

---

## Quick start

```bash
# Install dependencies
pip install -e ".[dev]"

# Configure secrets (never put these in repos.yaml)
cp .env.example .env
# Fill in: LINEAR_API_KEY, LINEAR_WEBHOOK_SECRET, LUCAS_API_KEY

# Pre-embed all codebases (run once, or after large changes)
source .venv/bin/activate
./scripts/run.sh embed-all

# Start the webhook server
./scripts/run.sh server

# Expose publicly via Tailscale Funnel
sudo tailscale funnel --bg --yes 8000

# Process a ticket manually (useful for testing)
./scripts/run.sh once FRO-154
```

---

## Project structure

```
linear-ticket-agent/
├── config/
│   └── repos.yaml              # Repo routing + non-secret config
├── src/
│   ├── linear/
│   │   └── __init__.py         # Linear GraphQL client
│   ├── rag/
│   │   ├── indexer.py          # AST chunking + embedding
│   │   ├── retriever.py        # Semantic search + DCI graph expansion
│   │   ├── graph.py            # DepGraph / FileNode data model
│   │   └── graph_extractor.py  # Import + call graph builder
│   ├── planner/
│   │   └── agent.py            # LLM planning agent (streaming)
│   ├── server/
│   │   ├── webhook.py          # FastAPI server + async worker pool
│   │   └── signature.py        # HMAC-SHA256 signature verification
│   └── worker/
│       ├── pipeline.py         # End-to-end pipeline + PipelineConfig
│       └── poller.py           # CLI + polling loop (alternative to webhook)
├── data/
│   ├── indices/                # Stored RAG indices (per repo, gitignored)
│   └── runs/                   # Per-ticket artifacts: plan.md + plan.json
├── scripts/
│   ├── run.sh                  # Shell entrypoint
│   └── embed_all.py            # Bulk index + embed all repos
├── .env.example                # Environment variable template
└── pyproject.toml
```

---

## Configuration

`config/repos.yaml` holds non-secret config only. Secrets (`LINEAR_API_KEY`, `LINEAR_WEBHOOK_SECRET`, `LUCAS_API_KEY`) live exclusively in `.env`.

Add a router for each repo:

```yaml
routers:
  - name: "my-repo"
    match:
      project_name: "My Project"   # matched against Linear project name
    repo_path: "/home/ubuntu/my-repo"
    file_extensions: [".ts", ".tsx", ".py"]
    exclude_dirs: ["node_modules", ".git", "__pycache__", ".next", "dist"]
```

---

## RAG indexing

The indexer uses Python's `ast` module for AST-aware chunking:

- **Python** — chunks by function/method/class boundaries, extracts docstrings and import lists
- **TypeScript / JS / Go / Rust** — falls back to blank-line-separated block chunking (tree-sitter parsing is wired but optional)

Each chunk stored in the index looks like:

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
  "embedding": [0.021, -0.008, ...]
}
```

Embeddings are cached in the index file. Re-running `embed-all` without `--force` only embeds new/changed chunks.

---

## Known limitations

- **`_history` cooldown is in-memory** — if the server restarts, it forgets, and a pending Linear retry could double-process a ticket.
- **Router loads `repos.yaml` twice per request** — once in the webhook handler and once inside `process_ticket()`. These are redundant and could drift if the file changes between the two calls.
- **No embedding fallback on retrieval** — if the embedding server is unreachable when a ticket arrives, retrieval returns zero results and the LLM gets no code context, producing a generic plan.

---

## Requirements

- Python 3.12+
- Linear API key + webhook secret
- Local LLM server (OpenAI-compatible) for planning — `LUCAS_PLANNER_URL`
- Local embedding server (OpenAI-compatible) — `LUCAS_EMBEDDING_URL`
- Tailscale with Funnel enabled (for public webhook URL)
