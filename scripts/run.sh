#!/usr/bin/env bash
set -euo pipefail

echo "=== Linear Agent ==="
echo ""
echo "Usage:"
echo "  ./scripts/run.sh server                  Start the FastAPI webhook server"
echo "  ./scripts/run.sh index [REPO]            Force re-index a single repo path"
echo "  ./scripts/run.sh embed-all [--force]     Index + embed all repos from repos.yaml"
echo ""

export LUCAS_CONFIG="${LUCAS_CONFIG:-/home/ubuntu/lucas-agent/config/repos.yaml}"
export PYTHONPATH="/home/ubuntu/lucas-agent/src"

cd /home/ubuntu/lucas-agent

case "${1:-server}" in
  server)
    PORT="${2:-8000}"
    echo "Starting webhook server on :$PORT"
    exec python3 -m uvicorn src.server.webhook:app \
        --host 127.0.0.1 \
        --port "$PORT" \
        --log-level info
    ;;
  index)
    REPO="${2:-/home/ubuntu/juno}"
    exec python3 -c "
from rag.indexer import index_repo, embed_chunks
result = index_repo('$REPO', indices_dir='/home/ubuntu/lucas-agent/data/indices', force_reindex=True)
chunks = embed_chunks(result.chunks)
result.chunks = chunks
result.save(indices_dir='/home/ubuntu/lucas-agent/data/indices')
print(f'Indexed {result.chunk_count} chunks from {result.repo_path}')
"
    ;;
  embed-all)
    shift
    exec python3 scripts/embed_all.py "$@"
    ;;
  *)
    echo "Unknown command: $1"
    exit 1
    ;;
esac
