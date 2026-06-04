"""Planning agent — DCI context + LLM planning, outputs structured plan."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

# Lazy import for sibling modules
def _load_retriever():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "retriever",
        str(Path(__file__).parent.parent / "rag" / "retriever.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["retriever"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@dataclass
class Plan:
    ticket_key: str
    ticket_title: str
    ticket_url: str
    summary: str
    files_to_change: list[dict] = field(default_factory=list)
    implementation_steps: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    validation_steps: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    raw_response: str = ""
    status: str = "unknown"

    def to_markdown(self) -> str:
        # If structured fields are present, use them
        has_structured = self.files_to_change or self.implementation_steps or self.risks
        if has_structured:
            lines = [
                f"# Implementation Plan: {self.ticket_key} — {self.ticket_title}",
                "",
                f"**URL:** {self.ticket_url}",
                f"**Status:** {self.status}",
                "",
                "## Summary",
                self.summary,
                "",
            ]
            if self.files_to_change:
                lines.append("## Files to Change")
                for fc in self.files_to_change:
                    lines.append(f"- **{fc.get('path', 'unknown')}** — {fc.get('reason', '')}")
                lines.append("")
            if self.implementation_steps:
                lines.append("## Implementation Steps")
                for i, step in enumerate(self.implementation_steps, 1):
                    lines.append(f"{i}. {step}")
                lines.append("")
            if self.risks:
                lines.append("## Risks & Concerns")
                for r in self.risks:
                    lines.append(f"- {r}")
                lines.append("")
            if self.validation_steps:
                lines.append("## Validation Steps")
                for v in self.validation_steps:
                    lines.append(f"- {v}")
                lines.append("")
            if self.questions:
                lines.append("## Open Questions")
                for q in self.questions:
                    lines.append(f"- {q}")
                lines.append("")
        else:
            # Fallback: emit the raw response
            lines = [
                f"# Implementation Plan: {self.ticket_key} — {self.ticket_title}",
                "",
                f"**URL:** {self.ticket_url}",
                f"**Status:** {self.status}",
                "",
                "## Raw Plan",
                self.raw_response,
                "",
            ]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "ticket_key": self.ticket_key,
            "ticket_title": self.ticket_title,
            "ticket_url": self.ticket_url,
            "summary": self.summary,
            "files_to_change": self.files_to_change,
            "implementation_steps": self.implementation_steps,
            "risks": self.risks,
            "validation_steps": self.validation_steps,
            "questions": self.questions,
            "status": self.status,
        }


HIGH_RISK_TERMS = [
    "auth", "authentication", "permission", "role", "billing", "payment",
    "stripe", "secret", ".env", "environment variable", "database migration",
    "migration", "production", "deploy", "terraform", "iam", "security",
    "password", "token",
]


class PlanningAgent:
    """Generate implementation plans using an LLM with DCI context (streaming)."""

    def __init__(
        self,
        retriever,
        *,
        api_key: Optional[str] = None,
        model: str = "stepfun-ai/Step-3.7-Flash-NVFP4",
        base_url: str = "http://100.103.35.49:8000/v1",
        runs_dir: str = "/home/ubuntu/lucas-agent/data/runs",
    ) -> None:
        self.retriever = retriever
        self.api_key = api_key or os.environ.get("LUCAS_API_KEY", "lm-studio")
        self.model = model
        self.base_url = base_url
        self.runs_dir = Path(runs_dir)

    def plan(self, ticket: dict) -> Plan:
        issue_key = ticket.get("identifier", "unknown")
        title = ticket.get("title", "untitled")
        url = ticket.get("url", "")
        description = ticket.get("description", "") or "No description provided."

        # Quick risk pre-check
        text_lower = f"{title} {description}".lower()
        high_risk_hits = [t for t in HIGH_RISK_TERMS if t in text_lower]

        if high_risk_hits:
            return Plan(
                ticket_key=issue_key, ticket_title=title, ticket_url=url,
                summary=f"High-risk terms: {', '.join(high_risk_hits)}. Requires human approval.",
                status="blocked",
                risks=[f"Contains high-risk term: {t}" for t in high_risk_hits],
                questions=[
                    "Does this touch auth, billing, DB migrations, or deploy?",
                    "Has a senior engineer reviewed this?",
                ],
            )

        # DCI retrieval
        rag_query = f"{title}\n{description}"
        context = self.retriever.format_context(rag_query, top_k=12)

        # Truncate context to keep token count manageable for local model
        max_context = 3000
        if len(context) > max_context:
            context = context[:max_context] + "\n... (context truncated)"

        system = (
            "You are a senior engineer creating implementation plans. Given a ticket and "
            "codebase context, produce a concrete, actionable plan in markdown. "
            "Be specific about file paths and function names. "
            "Status must be one of: ready, needs_info, human_required, blocked."
        )
        user_prompt = (
            f"## Ticket\n"
            f"- Key: {issue_key}\n"
            f"- Title: {title}\n"
            f"- URL: {url}\n\n"
            f"## Description\n{description}\n\n"
            f"## Relevant Code\n{context}\n\n"
            "## Task\nWrite a short implementation plan (3-5 bullets). At the end add JSON:\n\n"
            '```json\n{\n  "status": "ready|needs_info|human_required|blocked",\n  '
            '"files_to_change": [{"path": "path", "reason": "why"}],\n  '
            '"steps": ["step 1", "step 2"],\n  '
            '"risks": ["risk"],\n  '
            '"validation": ["test or command"]\n}\n```\n\n'
            "Keep the JSON valid and complete."
        )

        raw_response = self._call_llm(system, user_prompt)
        return self._parse_response(issue_key, title, url, raw_response)

    def _call_llm(self, system: str, user_prompt: str) -> str:
        try:
            from openai import OpenAI
        except ImportError:
            raise RuntimeError("openai package required")

        client = OpenAI(base_url=self.base_url, api_key=self.api_key)

        try:
            # Use streaming to handle reasoning models
            stream = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=8192,
                temperature=0.1,
                stream=True,
            )
            content_parts: list[str] = []
            for chunk in stream:
                delta = chunk.choices[0].delta
                if delta.content:
                    content_parts.append(delta.content)
            return "".join(content_parts)
        except Exception as e:
            raise RuntimeError(f"LLM call failed ({self.base_url}): {e}") from e

    def _parse_response(self, issue_key: str, title: str, url: str, raw: str) -> Plan:
        json_block = None
        if "```json" in raw:
            json_str = raw.split("```json")[1].split("```")[0].strip()
            try:
                json_block = json.loads(json_str)
            except json.JSONDecodeError:
                pass
        elif raw.strip().startswith("{"):
            try:
                json_block = json.loads(raw)
            except json.JSONDecodeError:
                pass

        status = json_block.get("status", "ready") if json_block else "ready"
        return Plan(
            ticket_key=issue_key,
            ticket_title=title,
            ticket_url=url,
            summary=raw.split("##")[0].strip() if raw else "Plan generated.",
            files_to_change=json_block.get("files_to_change", []) if json_block else [],
            implementation_steps=json_block.get("steps", []) if json_block else [],
            risks=json_block.get("risks", []) if json_block else [],
            validation_steps=json_block.get("validation", []) if json_block else [],
            questions=json_block.get("questions", []) if json_block else [],
            raw_response=raw,
            status=status,
        )

    def save_plan(self, plan: Plan) -> Path:
        safe_key = plan.ticket_key.replace("/", "_").replace("\\", "_")
        run_dir = self.runs_dir / safe_key
        run_dir.mkdir(parents=True, exist_ok=True)
        md_path = run_dir / "plan.md"
        md_path.write_text(plan.to_markdown())
        json_path = run_dir / "plan.json"
        json_path.write_text(json.dumps(plan.to_dict(), indent=2, default=str))
        return md_path
