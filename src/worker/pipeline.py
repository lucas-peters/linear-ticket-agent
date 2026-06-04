"""Main processing pipeline: ticket -> DCI index -> plan -> output."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from linear import LinearClient
from rag.indexer import index_repo, embed_chunks, IndexerResult
from rag.retriever import CodebaseRetriever
from planner.agent import PlanningAgent, Plan


@dataclass
class PipelineConfig:
    """Configuration loaded from repos.yaml."""
    routers: list[dict] = field(default_factory=list)
    linear_team_key: str = "FRO"
    poll_interval: int = 300
    
    # LLM endpoints
    planner_model: str = "stepfun-ai/Step-3.7-Flash-NVFP4"
    planner_base_url: str = "http://100.103.35.49:8000/v1"
    planner_api_key: str = "lm-studio"
    
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embedding_base_url: str = "http://100.103.35.49:8001/v1"
    embedding_api_key: str = "lm-studio"
    
    top_k: int = 12
    dci_hops: int = 1
    indices_dir: str = "/opt/lucas-agent/data/indices"
    runs_dir: str = "/opt/lucas-agent/data/runs"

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
            planner_api_key=default.get("planner_api_key", "lm-studio"),
            embedding_model=default.get("embedding_model", "Qwen/Qwen3-Embedding-0.6B"),
            embedding_base_url=default.get("embedding_base_url", "http://100.103.35.49:8001/v1"),
            embedding_api_key=default.get("embedding_api_key", "lm-studio"),
            top_k=default.get("top_k", 12),
            dci_hops=default.get("dci_hops", 1),
            indices_dir=default.get("indices_dir", "/opt/lucas-agent/data/indices"),
            runs_dir=default.get("runs_dir", "/opt/lucas-agent/data/runs"),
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
        print(f"\n{'='*60}")
        print(f"  DCI Pipeline: {issue_key}")
        print(f"{'='*60}")

        # 1. Fetch
        print(f"[1/5] Fetching {issue_key}...")
        ticket = self.linear.get_issue(issue_key)
        print(f"       -> {ticket['title']} [{ticket['state']['name']}]")

        # 2. Route
        print(f"[2/5] Routing...")
        router = self.config.route(issue_key, ticket=ticket)
        if not router:
            raise ValueError(f"No router for {issue_key}")
        repo_path = router["repo_path"]
        print(f"       -> {repo_path}")

        # 3. Index (with DCI graph)
        print(f"[3/5] Indexing + dependency graph...")
        idx = index_repo(
            repo_path,
            indices_dir=self.config.indices_dir,
            file_extensions=router.get("file_extensions"),
            exclude_dirs=set(router.get("exclude_dirs", [])),
            force_reindex=False,
        )
        print(f"       -> {idx.chunk_count} chunks, {idx.file_count} files")

        embedded = sum(1 for c in idx.chunks if c.embedding is not None)
        if embedded == 0:
            print(f"       -> Embedding {idx.chunk_count} chunks...")
            from rag.indexer import embed_chunks
            chunks = embed_chunks(
                idx.chunks,
                model=self.config.embedding_model,
                base_url=self.config.embedding_base_url,
                api_key=self.config.embedding_api_key,
            )
            idx.chunks = chunks
            idx.save(indices_dir=self.config.indices_dir)
            embedded = sum(1 for c in idx.chunks if c.embedding is not None)
            print(f"       -> Embedded {embedded}/{idx.chunk_count} chunks")
        else:
            print(f"       -> {embedded}/{idx.chunk_count} chunks already embedded")

        # 4. DCI retrieval
        print(f"[4/5] DCI retrieval (semantic + graph expansion)...")
        retriever = CodebaseRetriever(idx)
        
        # Set env for retriever if needed
        os.environ.setdefault("LUCAS_EMBEDDING_URL", self.config.embedding_base_url)
        os.environ.setdefault("LUCAS_EMBEDDING_MODEL", self.config.embedding_model)
        os.environ.setdefault("LUCAS_API_KEY", self.config.embedding_api_key)
        
        # 5. Plan
        print(f"[5/5] Planning with {self.config.planner_model}...")
        planner = PlanningAgent(
            retriever,
            model=self.config.planner_model,
            base_url=self.config.planner_base_url,
        )
        plan = planner.plan(ticket)
        
        md_path = planner.save_plan(plan)
        print(f"\n  Status: {plan.status}")
        print(f"  Files affected: {len(plan.files_to_change)}")
        print(f"  Plan saved: {md_path}")

        # Post to Linear
        if post_comment:
            if plan.status in ("ready", "needs_info", "human_required"):
                comment = self.linear.post_comment(ticket["id"], plan.to_markdown())
                print(f"  Posted to Linear: {comment.get('url', 'ok')}")
            elif plan.status == "blocked":
                notice = f"""## Automated Plan: {issue_key}

**Status: BLOCKED — Human review required**

High-risk terms detected: {', '.join(plan.risks)}

See artifact: `{md_path}`"""
                self.linear.post_comment(ticket["id"], notice)

        return plan
