"""FastAPI webhook server – receives Linear issue events, queues them for processing."""
from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from typing import Optional

from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from hmac import compare_digest
import hashlib
import hmac as hmac_mod

from linear import LinearClient
from logging_config import setup_logging  # noqa: E402
from server.signature import verify_linear_signature  # noqa: E402
from worker.pipeline import PipelineConfig, TicketPipeline  # noqa: E402

setup_logging(level=os.environ.get("LUCAS_LOG_LEVEL", "INFO"))
logger = logging.getLogger("lucas.server")
app = FastAPI(title="Lucas Agent – Linear Webhook Server")

# ---------------------------------------------------------------------------
# In-memory state (single-process; use Redis for production / multi-worker)
# ---------------------------------------------------------------------------
_job_queue: asyncio.Queue = asyncio.Queue()
_worker_task: Optional[asyncio.Task] = None
_history: dict[str, float] = {}          # issue_id → last-processed epoch


# ---------------------------------------------------------------------------
# Background worker pool
# ---------------------------------------------------------------------------
class _WorkerPool:
    def __init__(self, config: PipelineConfig, concurrency: int = 2) -> None:
        self.config = config
        self.concurrency = concurrency
        self._tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        for _ in range(self.concurrency):
            t = asyncio.create_task(self._run())
            self._tasks.append(t)

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _run(self) -> None:
        while True:
            job = await _job_queue.get()
            try:
                await self._process(job)
            except Exception:
                logger.exception("Job %s failed", job.get("job_id"))
            finally:
                _job_queue.task_done()

    async def _process(self, job: dict) -> None:
        issue_id   = job["issue_id"]
        repo_path  = job["repo_path"]
        action     = job.get("action", "")

        # Cooldown – Linear retries on network errors
        now = time.time()
        last = _history.get(issue_id, 0)
        if now - last < 120:
            logger.info("Skipping %s – processed %.0fs ago", issue_id, now - last)
            return

        _history[issue_id] = now

        logger.info("Processing %s (action=%s, repo=%s)", issue_id, action, repo_path)
        pipeline = TicketPipeline(self.config)

        try:
            await asyncio.to_thread(
                pipeline.process_ticket,
                issue_id,
                post_comment=True,
            )
            logger.info("✓ %s", issue_id)
        except Exception:
            logger.exception("Pipeline error for %s", issue_id)


_pool: Optional[_WorkerPool] = None


def _get_pool() -> _WorkerPool:
    global _pool
    if _pool is None:
        _pool = _WorkerPool(PipelineConfig.load())
    return _pool


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {"status": "ok", "queue": _job_queue.qsize()}


@app.post("/webhook/linear")
async def linear_webhook(request: Request):
    """Linear → Lucas Agent entrypoint."""

    # 1. Raw body & signature check
    raw_body = await request.body()
    sig = request.headers.get("linear-signature", "")
    secret = os.environ.get("LINEAR_WEBHOOK_SECRET", "")

    if not verify_linear_signature(raw_body, sig, secret):
        logger.warning(
            "Bad signature from %s | header='X-Linear-Signature'=%r | all_headers=%s",
            request.client,
            sig,
            dict(request.headers),
        )
        raise HTTPException(status_code=401, detail="Invalid signature")

    # 2. Parse
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON")

    action = payload.get("action", "")
    data   = payload.get("data") or {}
    logger.info("Webhook: action=%r type=%r", action, payload.get("type", ""))

    # 3. Filter: we only care about issue create
    if action not in ("create"):
        logger.info("Ignoring action=%r", action)
        return JSONResponse({"status": "ignored", "action": action})

    issue_id    = data.get("id", "")
    identifier  = data.get("identifier", issue_id)
    project     = data.get("project") or {}
    project_name = project.get("name", "")

    if not issue_id:
        raise HTTPException(status_code=400, detail="Missing issue id")

    # 4. Router
    router = _route(identifier, project_name, data)
    logger.info("Routing %s (project=%r) -> router=%s", identifier, project_name, router["name"] if router else None)
    if not router:
        logger.warning("No router for %s (project=%s)", identifier, project_name)
        return JSONResponse({"status": "no_router", "issue": identifier})

    repo_path = router.get("repo_path", "")

    # 5. Enqueue
    job = {
        "job_id":    uuid.uuid4().hex[:12],
        "issue_id":  identifier,
        "repo_path": repo_path,
        "action":    action,
    }
    await _job_queue.put(job)
    logger.info("Queued %s → %s", identifier, repo_path)
    return JSONResponse({"status": "queued", "job_id": job["job_id"]})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _route(issue_id: str, project_name: str, ticket: dict | None = None) -> dict | None:
    from worker.pipeline import PipelineConfig
    config = PipelineConfig.load()
    return config.route(issue_id, ticket=ticket)


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def _startup():
    pool = _get_pool()
    await pool.start()
    logger.info("Worker pool started (concurrency=%d)", pool.concurrency)


@app.on_event("shutdown")
async def _shutdown():
    global _pool
    if _pool:
        await _pool.stop()
        _pool = None
        logger.info("Worker pool stopped")
