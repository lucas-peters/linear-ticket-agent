#!/usr/bin/env bash
set -euo pipefail

echo "=== Lucas Agent ==="
echo ""
echo "Usage:"
echo "  ./scripts/run.sh once [TICKET]     Process a ticket (or poll for new)"
echo "  ./scripts/run.sh poll [INTERVAL]   Continuous polling"
echo "  ./scripts/run.sh index             Force reindex a repo"
echo ""

export LUCAS_CONFIG="${LUCAS_CONFIG:-/opt/lucas-agent/config/repos.yaml}"
export PYTHONPATH="/opt/lucas-agent/src"

cd /opt/lucas-agent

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
    REPO="${2:-/opt/intern-replacer/control/repos/juno}"
    exec python3 -c "
from src.rag.indexer import index_repo, embed_chunks, CodeChunk
result = index_repo('$REPO', force_reindex=True)
chunks = embed_chunks(result.chunks)
result.save()
print(f'Indexed {result.chunk_count} chunks from {result.repo_path}')
"
    ;;
  *)
    echo "Unknown command: $1"
    exit 1
    ;;
esac
