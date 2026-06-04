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
logger = logging.getLogger("linear-agent.server")
app = FastAPI(title="Lucas Agent – Linear Webhook Server")

# ---------------------------------------------------------------------------
# In-memory state (single-process; use Redis for production / multi-worker)
# ---------------------------------------------------------------------------
_job_queue: asyncio.Queue = asyncio.Queue()
_worker_task: Optional[asyncio.Task] = None
_history: dict[str, float] = {}          # issue_id → last-queued epoch
_COOLDOWN_SECS = 120                     # ignore duplicate webhooks within this window


# ---------------------------------------------------------------------------
# Background worker pool
# ---------------------------------------------------------------------------
class _WorkerPool:
    def __init__(self, config: PipelineConfig, concurrency: int = 1) -> None:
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

    # 5. Deduplicate — reject if we've already queued this ticket recently
    now = time.time()
    last = _history.get(identifier, 0)
    if now - last < _COOLDOWN_SECS:
        logger.info("Duplicate webhook ignored — %s queued %.0fs ago", identifier, now - last)
        return JSONResponse({"status": "duplicate", "issue": identifier})
    _history[identifier] = now

    # 6. Enqueue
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
# ---------------------------------------------------------------------------
# GitHub webhook — push and merged PR → git pull + reindex
# ---------------------------------------------------------------------------
@app.post("/webhook/github")
async def github_webhook(request: Request):
    raw_body = await request.body()

    # --- signature verification ---
    secret = os.environ.get("GITHUB_WEBHOOK_SECRET", "")
    sig = request.headers.get("x-hub-signature-256", "")
    if secret:
        expected = "sha256=" + hmac_mod.new(
            secret.encode(), raw_body, hashlib.sha256
        ).hexdigest()
        if not compare_digest(expected, sig):
            logger.warning("Bad GitHub webhook signature")
            raise HTTPException(status_code=401, detail="Invalid signature")

    gh_event = request.headers.get("x-github-event", "")

    # GitHub sends a ping on first setup
    if gh_event == "ping":
        logger.info("GitHub ping received")
        return JSONResponse({"status": "pong"})

    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON")

    if gh_event != "push":
        logger.info("GitHub event ignored — %s", gh_event)
        return JSONResponse({"status": "ignored", "reason": f"unhandled event: {gh_event}"})

    # ref = "refs/heads/staging"
    ref = payload.get("ref", "")
    if not ref.startswith("refs/heads/"):
        return JSONResponse({"status": "ignored", "reason": "not a branch push"})

    branch = ref.removeprefix("refs/heads/")
    full_name = (payload.get("repository") or {}).get("full_name", "")

    if not branch or not full_name:
        raise HTTPException(status_code=400, detail="Could not determine branch or repo")

    # --- match against repos.yaml ---
    cfg = PipelineConfig.load()
    router = None
    for r in cfg.routers:
        if r.get("github_repo", "").lower() == full_name.lower():
            router = r
            break
    if not router:
        logger.info("GitHub event ignored — unknown repo %s", full_name)
        return JSONResponse({"status": "ignored", "reason": "unknown repo"})

    tracked_branch = router.get("branch", "main")
    if branch != tracked_branch:
        logger.info(
            "GitHub event ignored — %s targeted %s, tracking %s",
            full_name, branch, tracked_branch,
        )
        return JSONResponse({"status": "ignored", "reason": f"branch {branch!r} != tracked {tracked_branch!r}"})

    repo_path = router["repo_path"]
    logger.info(
        "GitHub %s: %s → %s — pulling + reindexing %s",
        gh_event, full_name, branch, repo_path,
    )

    def _pull_and_reindex():
        import subprocess
        try:
            # 1. git pull
            logger.info("git pull origin %s in %s", branch, repo_path)
            result = subprocess.run(
                ["git", "pull", "origin", branch],
                cwd=repo_path,
                check=True,
                capture_output=True,
                text=True,
            )
            logger.info("git pull output: %s", result.stdout.strip() or "(already up to date)")

            # 2. reindex
            from rag.indexer import index_repo as _idx, embed_chunks as _emb
            idx = _idx(
                repo_path,
                branch=branch,
                indices_dir=cfg.indices_dir,
                file_extensions=router.get("file_extensions"),
                exclude_dirs=set(router.get("exclude_dirs", [])),
                force_reindex=True,
            )

            # 3. re-embed
            chunks = _emb(
                idx.chunks,
                model=cfg.embedding_model,
                base_url=cfg.embedding_base_url,
                api_key=cfg.api_key,
            )
            idx.chunks = chunks
            idx.save(indices_dir=cfg.indices_dir)
            logger.info(
                "Reindex complete — %s (%s): %d chunks, %d files",
                repo_path, branch, idx.chunk_count, idx.file_count,
            )
        except subprocess.CalledProcessError as e:
            logger.exception("git pull failed for %s: %s", repo_path, e.stderr)
        except Exception:
            logger.exception("Reindex failed for %s (%s)", repo_path, branch)

    asyncio.get_event_loop().run_in_executor(None, _pull_and_reindex)
    return JSONResponse({"status": "queued", "event": gh_event, "repo": full_name, "branch": branch})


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
