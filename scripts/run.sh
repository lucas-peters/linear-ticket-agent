#!/usr/bin/env bash
set -euo pipefail

echo "=== Lucas Agent ==="
echo ""
echo "Usage:"
echo "  ./scripts/run.sh once [TICKET]     Process a specific ticket (or poll for new)"
echo "  ./scripts/run.sh poll [INTERVAL]   Continuous polling loop"
echo "  ./scripts/run.sh index [REPO]      Force re-index a repo"
echo "  ./scripts/run.sh server            Start the FastAPI webhook server"
echo ""

export LUCAS_CONFIG="${LUCAS_CONFIG:-/home/ubuntu/lucas-agent/config/repos.yaml}"
export PYTHONPATH="/home/ubuntu/lucas-agent/src"

cd /home/ubuntu/lucas-agent

case "${1:-once}" in
  once)
    TICKET="${2:-}"
    if [ -n "$TICKET" ]; then
      exec python3 -m src.worker.poller --ticket "$TICKET"
    else
      exec python3 -m src.worker.poller
    fi
    ;;
  poll)
    INTERVAL="${2:-300}"
    exec python3 -m src.worker.poller --poll --interval "$INTERVAL"
    ;;
  index)
    REPO="${2:-/home/ubuntu/juno}"
    exec python3 -c "
from src.rag.indexer import index_repo, embed_chunks
result = index_repo('$REPO', force_reindex=True)
chunks = embed_chunks(result.chunks)
result.save()
print(f'Indexed {result.chunk_count} chunks from {result.repo_path}')
"
    ;;
  server)
    PORT="${2:-8000}"
    echo "Starting webhook server on :$PORT"
    exec python3 -m uvicorn src.server.webhook:app \
        --host 0.0.0.0 \
        --port "$PORT" \
        --log-level info
    ;;
  *)
    echo "Unknown command: $1"
    exit 1
    ;;
esac
