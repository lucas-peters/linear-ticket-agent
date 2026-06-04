"""Main processing pipeline: ticket -> DCI index -> plan -> output."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("linear-agent.pipeline")

from linear import LinearClient
from rag.indexer import index_repo, embed_chunks, IndexerResult
from rag.retriever import CodebaseRetriever
from planner.agent import PlanningAgent, Plan


def _detect_branch(repo_path: str) -> str:
    """Return the current checked-out branch for a local git repo."""
    try:
        import subprocess
        out = subprocess.check_output(
            ["git", "branch", "--show-current"],
            cwd=repo_path,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "main"
    except Exception:
        return "main"


@dataclass
class PipelineConfig:
    """Configuration loaded from repos.yaml."""
    routers: list[dict] = field(default_factory=list)
    linear_team_key: str = "FRO"
    poll_interval: int = 300
    
    # LLM endpoints
    planner_model: str = "stepfun-ai/Step-3.7-Flash-NVFP4"
    planner_base_url: str = "http://100.103.35.49:8000/v1"
    
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embedding_base_url: str = "http://100.103.35.49:8001/v1"

    @property
    def api_key(self) -> str:
        """API key for both LLM and embedding endpoints — from LUCAS_API_KEY env only."""
        return os.environ.get("LUCAS_API_KEY", "lm-studio")
    
    top_k: int = 12
    dci_hops: int = 1
    indices_dir: str = "/home/ubuntu/lucas-agent/data/indices"
    runs_dir: str = "/home/ubuntu/lucas-agent/data/runs"
    planner_type: str = "single_shot"  # "single_shot" | "agent_loop"

    @classmethod
    def load(cls, path: str | None = None) -> PipelineConfig:
        if path is None:
            path = os.environ.get(
                "LUCAS_CONFIG",
                "/home/ubuntu/lucas-agent/config/repos.yaml",
            )
        import yaml
        with open(path) as f:
            raw = yaml.safe_load(f)
        
        default = raw.get("default", {})
        config = cls(
            routers=raw.get("routers", []),
            linear_team_key=default.get("linear_team_key", "FRO"),
            poll_interval=default.get("poll_interval", 300),
            planner_model=default.get("planner_model", "stepfun-ai/Step-3.7-Flash-NVFP4"),
            planner_base_url=default.get("planner_base_url", "http://100.103.35.49:8000/v1"),
            embedding_model=default.get("embedding_model", "Qwen/Qwen3-Embedding-0.6B"),
            embedding_base_url=default.get("embedding_base_url", "http://100.103.35.49:8001/v1"),
            top_k=default.get("top_k", 12),
            dci_hops=default.get("dci_hops", 1),
            indices_dir=default.get("indices_dir", "/opt/lucas-agent/data/indices"),
            runs_dir=default.get("runs_dir", "/opt/lucas-agent/data/runs"),
            planner_type=default.get("planner_type", "single_shot"),
        )
        return config

    def route(self, issue_key: str, ticket: dict | None = None) -> dict[str, Any] | None:
        """Find router config for a given issue key.

        Priority: project_name match > team_key > issue_prefix.
        """
        # Extract project name from ticket if available
        project_name = None
        if ticket and ticket.get("project") and ticket["project"].get("name"):
            project_name = ticket["project"]["name"]

        for router in self.routers:
            match = router.get("match", {})

            # Highest priority: exact project name match
            if project_name:
                raw_projects = match.get("project_name", [])
                # Normalize to list
                if isinstance(raw_projects, str):
                    router_projects = [raw_projects.upper()]
                else:
                    router_projects = [p.upper() for p in raw_projects]
                if project_name.upper() in router_projects:
                    return router

            # Fallback: team key prefix match
            team_key = match.get("team_key", "")
            if team_key and issue_key.upper().startswith(team_key.upper()):
                return router

            # Fallback: issue prefix match
            prefixes = match.get("issue_prefix", [])
            if any(issue_key.upper().startswith(p.upper()) for p in prefixes):
                return router
        return None


class TicketPipeline:
    """End-to-end: ticket -> DCI index -> plan -> Linear comment."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.linear = LinearClient()

    def process_ticket(self, issue_key: str, post_comment: bool = True) -> Plan:
        """Run the full DCI pipeline for one ticket."""
        logger.info("\n%s", "=" * 60)
        logger.info("  DCI Pipeline: %s", issue_key)
        logger.info("%s", "=" * 60)

        # 1. Fetch
        logger.info("[1/5] Fetching %s...", issue_key)
        ticket = self.linear.get_issue(issue_key)
        logger.info("       -> %s [%s]", ticket['title'], ticket['state']['name'])

        # 2. Route
        logger.info("[2/5] Routing...")
        router = self.config.route(issue_key, ticket=ticket)
        if not router:
            raise ValueError(f"No router for {issue_key}")
        repo_path = router["repo_path"]
        logger.info("       -> %s", repo_path)

        # 3. Index (with DCI graph)
        logger.info("[3/5] Indexing + dependency graph...")
        # Detect / read branch from router config; fallback to git HEAD
        branch = router.get("branch") or _detect_branch(repo_path)
        logger.info("       -> branch=%s", branch)
        idx = index_repo(
            repo_path,
            branch=branch,
            indices_dir=self.config.indices_dir,
            file_extensions=router.get("file_extensions"),
            exclude_dirs=set(router.get("exclude_dirs", [])),
            force_reindex=False,
        )
        logger.info("       -> %d chunks, %d files", idx.chunk_count, idx.file_count)

        embedded = sum(1 for c in idx.chunks if c.embedding is not None)
        if embedded == 0:
            logger.info("       -> Embedding %d chunks...", idx.chunk_count)
            from rag.indexer import embed_chunks
            chunks = embed_chunks(
                idx.chunks,
                model=self.config.embedding_model,
                base_url=self.config.embedding_base_url,
                api_key=self.config.api_key,
            )
            idx.chunks = chunks
            idx.save(indices_dir=self.config.indices_dir)
            embedded = sum(1 for c in idx.chunks if c.embedding is not None)
            logger.info("       -> Embedded %d/%d chunks", embedded, idx.chunk_count)
        else:
            logger.info("       -> %d/%d chunks already embedded", embedded, idx.chunk_count)

        # 4. DCI retrieval
        logger.info("[4/5] DCI retrieval (semantic + graph expansion)...")
        retriever = CodebaseRetriever(idx)
        
        # Set env for retriever if needed
        os.environ.setdefault("LUCAS_EMBEDDING_URL", self.config.embedding_base_url)
        os.environ.setdefault("LUCAS_EMBEDDING_MODEL", self.config.embedding_model)
        os.environ.setdefault("LUCAS_API_KEY", self.config.api_key)
        
        # 5. Plan
        logger.info("[5/5] Planning with %s...", self.config.planner_model)
        if self.config.planner_type == "agent_loop":
            from planner.loop_planner import AgentLoopPlanner
            planner = AgentLoopPlanner(
                idx,
                retriever=retriever,
                model=self.config.planner_model,
                base_url=self.config.planner_base_url,
            )
        else:
            planner = PlanningAgent(
                retriever,
                model=self.config.planner_model,
                base_url=self.config.planner_base_url,
            )
        plan = planner.plan(ticket)

        # Save plan artifacts (works for both planner types)
        safe_key = plan.ticket_key.replace("/", "_").replace("\\", "_")
        run_dir = Path(self.config.runs_dir) / safe_key
        run_dir.mkdir(parents=True, exist_ok=True)
        md_path = run_dir / "plan.md"
        md_path.write_text(plan.to_markdown())
        json_path = run_dir / "plan.json"
        json_path.write_text(json.dumps(plan.to_dict(), indent=2, default=str))
        logger.info("\n  Status: %s", plan.status)
        logger.info("  Files affected: %d", len(plan.files_to_change))
        logger.info("  Plan saved: %s", md_path)

        # Post to Linear
        if post_comment:
            if plan.status in ("ready", "needs_info", "human_required"):
                comment = self.linear.post_comment(ticket["id"], plan.to_markdown())
                logger.info("  Posted to Linear: %s", comment.get('url', 'ok'))
            elif plan.status == "blocked":
                notice = f"""## Automated Plan: {issue_key}

**Status: BLOCKED — Human review required**

High-risk terms detected: {', '.join(plan.risks)}

See artifact: `{md_path}`"""
                self.linear.post_comment(ticket["id"], notice)

        return plan
