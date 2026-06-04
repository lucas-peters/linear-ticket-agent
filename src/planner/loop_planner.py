"""Multi-turn agent loop planner — LLM explores the codebase via tools before planning.

Hybrid RAG + DCI (Direct Corpus Interaction):
  - RAG tools: search_code (semantic), get_dependencies (graph)
  - DCI tools: rg, grep, find, cat, head (raw corpus search)
  - Shared:    read_file, list_files
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("linear-agent.planner")

from .agent import Plan, HIGH_RISK_TERMS


# ------------------------------------------------------------------ #
# Configuration                                                       #
# ------------------------------------------------------------------ #
@dataclass
class ToolUseConfig:
    max_turns: int = 8
    max_tool_chars: int = 4000
    max_system_tokens: int = 2000   # initial context sentinel


# ------------------------------------------------------------------ #
# Allowed repos (DCI sandbox)                                         #
# ------------------------------------------------------------------ #
ALLOWED_REPO_ROOTS: list[str] = [
    "/home/ubuntu/juno",
    "/home/ubuntu/rhea",
    "/home/ubuntu/athena",
    "/home/ubuntu/neptune",
]

# Read-only commands the DCI shell tool may run
DCI_ALLOWED_COMMANDS = {"rg", "grep", "find", "head", "tail", "cat", "wc", "ls", "sed", "sort", "cut", "uniq", "tr"}

# Patterns that must never appear in a DCI command (even inside quotes)
_DCI_DANGEROUS = [
    (re.compile(r"\bsed\b[^|]*\s-(?:[a-zA-Z]*i|-in-place)\b"), "sed -i"),
    (re.compile(r"\bfind\b[^|]*\s-delete\b"), "find -delete"),
    (re.compile(r"\bfind\b[^|]*\s-exec"), "find -exec"),
    (re.compile(r"\b(?:rm|mv|cp|dd|chmod|chown|tee|ln|mkdir|touch)\b"), "write command"),
]


def _validate_dci_command(cmd: str) -> str | None:
    """Return an error string if the command is unsafe, else None."""
    if "\n" in cmd:
        return "newlines not allowed"
    if len(cmd) > 2000:
        return "command too long"
    for pat, label in _DCI_DANGEROUS:
        if pat.search(cmd):
            return f"disallowed: {label}"
    # Strip quoted strings before checking for shell constructs
    bare = re.sub(r"'[^']*'", "", cmd)
    bare = re.sub(r'"[^"]*"', "", bare)
    for bad in ("`", "$(", "&&", "||", ";", ">", "<"):
        if bad in bare:
            return f"disallowed shell construct: {bad!r}"
    # Check each pipeline segment starts with an allowed command
    for seg in (s.strip() for s in cmd.split("|")):
        if not seg:
            return "empty pipeline segment"
        try:
            tokens = shlex.split(seg)
        except ValueError as e:
            return f"parse error: {e}"
        if not tokens:
            return "empty command"
        prog = tokens[0].split("/")[-1]
        if prog not in DCI_ALLOWED_COMMANDS:
            return f"command {prog!r} not in whitelist: {', '.join(sorted(DCI_ALLOWED_COMMANDS))}"
    return None


# ------------------------------------------------------------------ #
# Tool-call XML helpers (Step model outputs these as plain text)     #
# ------------------------------------------------------------------ #
def _format_tool_call(name: str, args: dict) -> str:
    """Format a tool call as a concise readable string for logging."""
    if name == "search_code":
        return f'search_code("{args.get("query", "")}")'
    if name == "rg":
        flags = f", {args['flags']}" if args.get("flags") else ""
        return f'rg("{args.get("pattern", "")}"{flags})'
    if name == "shell":
        return f'shell("{args.get("command", "")}")'
    if name == "read_file":
        path = args.get("path", "")
        start = args.get("start_line")
        end = args.get("end_line")
        if start or end:
            return f'read_file("{path}", lines {start}-{end})'
        return f'read_file("{path}")'
    if name == "list_files":
        pat = args.get("pattern", "")
        return f'list_files("{pat}")' if pat else "list_files()"
    if name == "get_dependencies":
        return f'get_dependencies("{args.get("path", "")}")'
    # fallback
    return f'{name}({json.dumps(args)[:120]})'


def _contains_tool_call_xml(text: str) -> bool:
    """Return True if the text contains tool-call XML the model output as plain text."""
    return bool(text and ("<tool_call>" in text or "<function=" in text))


def _strip_tool_call_xml(text: str) -> str:
    """Remove all tool-call XML blocks from text, return clean prose only."""
    if not text:
        return ""
    text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL)
    text = re.sub(r"<function=\w+>.*?</function>", "", text, flags=re.DOTALL)
    return text.strip()


def _parse_tool_call_xml(text: str) -> dict | None:
    """Parse a single tool call from the XML the Step model emits as plain text.

    Returns a dict shaped like an OpenAI tool_call so _execute_tool can run it.
    """
    m_name = re.search(r"<function=(\w+)>", text)
    if not m_name:
        return None
    name = m_name.group(1)
    args: dict[str, str] = {}
    for pm in re.finditer(r"<parameter=(\w+)>\s*(.*?)\s*</parameter>", text, re.DOTALL):
        args[pm.group(1)] = pm.group(2).strip()
    return {
        "id": "xml-parsed-0",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


# ------------------------------------------------------------------ #
# Tool definitions (OpenAI chat.completions tools= format)           #
# ------------------------------------------------------------------ #

# --- RAG tools ---
SEARCH_CODE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_code",
        "description": (
            "Semantic search across the codebase using embeddings. "
            "Best for fuzzy/conceptual queries when you don't know exact names. "
            "Example: search_code('how auth middleware works')"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language query describing what you're looking for.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Max results (default 5, max 12).",
                },
            },
            "required": ["query"],
        },
    },
}

GET_DEPENDENCIES_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_dependencies",
        "description": "Get 1-hop dependency graph neighbors for a file — files it imports and files that import/call it.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the source file.",
                },
            },
            "required": ["path"],
        },
    },
}

# --- DCI tools (Direct Corpus Interaction) ---
RG_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "rg",
        "description": (
            "Run ripgrep against the codebase. Best for exact matches: function names, "
            "imports, types, strings. Supports regex. Runs in the repo root directory. "
            "Examples: rg('createCampaign'), rg('import.*ClientForm', '--type ts'), "
            "rg('export (function|const)', '-g \"*.tsx\"')"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Search pattern (regex by default, use -F for literal).",
                },
                "flags": {
                    "type": "string",
                    "description": (
                        "Additional rg flags. Useful ones: "
                        "--type ts (TypeScript), --type py (Python), "
                        "-g '*.tsx' (glob filter), -l (files only), "
                        "-C 3 (context lines), -i (case insensitive), "
                        "-F (literal, no regex), -w (word boundary), "
                        "--count (match counts per file)"
                    ),
                },
            },
            "required": ["pattern"],
        },
    },
}

SHELL_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "shell",
        "description": (
            "Run a read-only shell command in the repo root. Allowed commands: "
            "find, cat, head, tail, ls, wc, sed (read-only), grep, sort, cut, uniq, tr. "
            "Pipes allowed. Examples: "
            "shell('find . -name \"*.tsx\" -path \"*/campaigns/*\"'), "
            "shell('cat frontend/src/app/page.tsx'), "
            "shell('head -50 backend/routes/api.ts'), "
            "shell('wc -l frontend/src/components/*.tsx')"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to run (read-only, pipes OK).",
                },
            },
            "required": ["command"],
        },
    },
}

# --- Shared tools ---
READ_FILE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": (
            "Read a source file from disk. Returns full file or a line range. "
            "The path is relative to the repo root."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the source file (e.g. 'frontend/src/app/page.tsx').",
                },
                "start_line": {
                    "type": "integer",
                    "description": "Start line (1-indexed, optional).",
                },
                "end_line": {
                    "type": "integer",
                    "description": "End line (inclusive, optional).",
                },
            },
            "required": ["path"],
        },
    },
}

LIST_FILES_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "list_files",
        "description": "List source files in the repo, optionally filtered by a substring pattern.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Optional filter (e.g. 'campaigns/', 'page.tsx', '*.py'). Case-insensitive.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max results (default 30, max 80).",
                },
            },
            "required": [],
        },
    },
}


# Turn 1: full set — RAG for initial orientation + DCI + file tools
AGENT_TOOLS_FULL: list[dict[str, Any]] = [
    SEARCH_CODE_TOOL,
    GET_DEPENDENCIES_TOOL,
    RG_TOOL,
    SHELL_TOOL,
    READ_FILE_TOOL,
    LIST_FILES_TOOL,
]

# Turn 2+: DCI only — agent now has specific names/paths, no need for fuzzy RAG
AGENT_TOOLS_DCI: list[dict[str, Any]] = [
    RG_TOOL,
    SHELL_TOOL,
    READ_FILE_TOOL,
    LIST_FILES_TOOL,
]

# Keep a single export name for anything that imports it externally
AGENT_TOOLS = AGENT_TOOLS_FULL


# ------------------------------------------------------------------ #
# Planner                                                             #
# ------------------------------------------------------------------ #
class AgentLoopPlanner:
    """Explore the codebase via multi-turn tool use, then produce a plan."""

    def __init__(
        self,
        index: Any,  # IndexerResult
        retriever: Any = None,
        *,
        api_key: str | None = None,
        model: str = "stepfun-ai/Step-3.7-Flash-NVFP4",
        base_url: str = "http://100.103.35.49:8000/v1",
        runs_dir: str = "/home/ubuntu/lucas-agent/data/runs",
        config: ToolUseConfig | None = None,
    ) -> None:
        self.index = index
        self.retriever = retriever
        self.api_key = api_key or os.environ.get("LUCAS_API_KEY", "lm-studio")
        self.model = model
        self.base_url = base_url
        self.runs_dir = Path(runs_dir)
        self.config = config or ToolUseConfig()
        self.repo_path = getattr(index, "repo_path", "")

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #
    def plan(self, ticket: dict) -> Plan:
        issue_key = ticket.get("identifier", "unknown")
        title = ticket.get("title", "untitled")
        url = ticket.get("url", "")
        description = ticket.get("description", "") or "No description provided."

        # ---- risk gate (same as PlanningAgent) ----
        text_lower = f"{title} {description}".lower()
        high_risk_hits = [t for t in HIGH_RISK_TERMS if t in text_lower]
        if high_risk_hits:
            return Plan(
                ticket_key=issue_key,
                ticket_title=title,
                ticket_url=url,
                summary=f"High-risk terms: {', '.join(high_risk_hits)}. Requires human approval.",
                status="blocked",
                risks=[f"Contains high-risk term: {t}" for t in high_risk_hits],
                questions=[
                    "Does this touch auth, billing, DB migrations, or deploy?",
                    "Has a senior engineer reviewed this?",
                ],
            )

        messages = self._build_initial_context(issue_key, title, url, description)

        final_content: str | None = None
        tool_log: list[str] = []

        for turn in range(self.config.max_turns):
            # After turn 0, inject a one-time message telling the model
            # RAG is done and it should switch to DCI-only exploration
            if turn == 1:
                messages.append({
                    "role": "system",
                    "content": (
                        "RAG phase complete. search_code and get_dependencies are no longer available. "
                        "For the rest of your exploration use only: rg, shell, read_file, list_files."
                    ),
                })

            # Two turns before the limit, nudge the model to start wrapping up
            if turn == self.config.max_turns - 2:
                messages.append({
                    "role": "system",
                    "content": (
                        f"{self.config.max_turns - turn} turns remaining. "
                        "If you have enough context, write the plan on your next response instead of calling more tools."
                    ),
                })

            # Turn 0: full tools (RAG + DCI). Turn 1+: DCI only
            tools = AGENT_TOOLS_FULL if turn == 0 else AGENT_TOOLS_DCI
            response = self._call_llm(messages, tools=tools)
            content = response.get("content", "") or ""
            tool_calls = response.get("tool_calls")

            # Build assistant message
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)

            if content:
                logger.info("[agent-loop] turn %d → model: %s", turn + 1, content[:300].replace("\n", " "))

            if tool_calls:
                logger.info("[agent-loop] turn %d → %d tool call(s):", turn + 1, len(tool_calls))
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    name = fn.get("name", "unknown")
                    raw_args = fn.get("arguments", "{}")
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except Exception:
                        args = {}
                    # Format a concise single-line summary of the call
                    arg_summary = _format_tool_call(name, args)
                    logger.info("[agent-loop]   → %s", arg_summary)
                    result = self._execute_tool(tc)
                    tool_log.append(name)
                    # Log a short snippet of what the tool returned
                    result_preview = result.replace("\n", " ")[:200].strip()
                    logger.info("[agent-loop]     ← %s", result_preview)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": result[: self.config.max_tool_chars],
                    })
            else:
                # No tool calls = LLM signals it's done exploring
                logger.info("[agent-loop] turn %d → final plan", turn + 1)
                final_content = content
                break

        # ---- exhausted: execute one last tool call if needed, then force plan ----
        if final_content is None:
            logger.info("[agent-loop] exhausted %d turns, forcing final plan", self.config.max_turns)
            messages.append({
                "role": "system",
                "content": (
                    "Exploration complete. Write the implementation plan now. "
                    "Do NOT call any tools.\n\n"
                    "Start with a short summary paragraph, then output exactly this JSON block:\n"
                    "```json\n"
                    '{"status": "ready|needs_info|human_required|blocked", '
                    '"files_to_change": [{"path": "...", "reason": "..."}], '
                    '"steps": ["..."], "risks": ["..."], "validation": ["..."]}\n'
                    "```"
                ),
            })
            final = self._call_llm_final(messages)
            final_content = final.get("content", "") or ""

            # Model output tool-call XML — parse and execute it, then retry
            if _contains_tool_call_xml(final_content):
                logger.info("[agent-loop] executing last requested tool call before forcing plan")
                tc = _parse_tool_call_xml(final_content)
                if tc:
                    tool_result = self._execute_tool(tc)
                    messages.append({"role": "assistant", "content": "", "tool_calls": [
                        {"id": "forced-0", "type": "function",
                         "function": tc.get("function", {})}
                    ]})
                    messages.append({"role": "tool", "tool_call_id": "forced-0",
                                     "content": tool_result[:self.config.max_tool_chars]})
                messages.append({
                    "role": "system",
                    "content": "Now write the plan. No more tool calls.",
                })
                final = self._call_llm_final(messages)
                final_content = final.get("content", "") or ""

        # Hard safety strip — never let raw tool-call XML reach the plan or Linear
        final_content = _strip_tool_call_xml(final_content)

        # If the model still couldn’t produce a plan, synthesize one from
        # the exploration history rather than posting a useless fallback
        if not final_content.strip():
            logger.info("[agent-loop] synthesising plan from exploration history")
            final_content = self._synthesise_from_history(messages, issue_key, title, url, description)

        return self._parse_plan(final_content, issue_key, title, url)

    # ------------------------------------------------------------------ #
    # LLM call                                                            #
    # ------------------------------------------------------------------ #
    def _call_llm(self, messages: list[dict], tools: list[dict] | None = None) -> dict[str, Any]:
        from openai import OpenAI
        client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools if tools is not None else AGENT_TOOLS_FULL,
                max_tokens=8192,
                temperature=0.1,
            )
        except Exception as e:
            raise RuntimeError(f"LLM call failed ({self.base_url}): {e}") from e
        msg = response.choices[0].message
        result: dict[str, Any] = {"content": (msg.content or "")}
        if msg.tool_calls:
            result["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
        return result

    def _call_llm_final(self, messages: list[dict]) -> dict[str, Any]:
        """Force a plan from the full exploration history.
        Uses tool_choice='none' to discourage tool calls; falls back to
        _call_llm_no_tools if the response is empty.
        """
        from openai import OpenAI
        client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=AGENT_TOOLS_DCI,
                tool_choice="none",
                max_tokens=8192,
                temperature=0.1,
            )
        except Exception as e:
            raise RuntimeError(f"LLM call failed ({self.base_url}): {e}") from e
        content = response.choices[0].message.content or ""
        return {"content": content}

    def _call_llm_no_tools(self, messages: list[dict]) -> dict[str, Any]:
        """Call the LLM with no tools parameter at all — used for synthesis
        on a fresh context where there is no tool history to confuse the model.
        """
        from openai import OpenAI
        client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=8192,
                temperature=0.1,
            )
        except Exception as e:
            raise RuntimeError(f"LLM call failed ({self.base_url}): {e}") from e
        content = response.choices[0].message.content or ""
        return {"content": content}

    # ------------------------------------------------------------------ #
    # Tool dispatch                                                       #
    # ------------------------------------------------------------------ #
    def _execute_tool(self, tool_call: dict) -> str:
        fn = tool_call.get("function", {})
        name = fn.get("name", tool_call.get("name", ""))
        raw_args = fn.get("arguments", tool_call.get("arguments", "{}"))
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except (json.JSONDecodeError, TypeError):
            args = {}

        try:
            handler = {
                # DCI tools
                "rg": self._tool_rg,
                "shell": self._tool_shell,
                # RAG tools
                "search_code": self._tool_search_code,
                "get_dependencies": self._tool_get_dependencies,
                # Shared
                "read_file": self._tool_read_file,
                "list_files": self._tool_list_files,
            }.get(name)
            if handler is None:
                return f"Unknown tool: {name}"
            return handler(args)
        except Exception as exc:
            logger.warning("[agent-loop] tool %s error: %s", name, exc)
            return f"Error in {name}: {exc}"

    # ------------------------------------------------------------------ #
    # DCI tool implementations                                           #
    # ------------------------------------------------------------------ #
    def _resolve_repo_path(self) -> str:
        """Return the repo root for DCI commands, validated against allow-list."""
        rp = self.repo_path
        if not rp:
            return ""
        rp_resolved = str(Path(rp).resolve())
        for allowed in ALLOWED_REPO_ROOTS:
            if rp_resolved.startswith(str(Path(allowed).resolve())):
                return rp_resolved
        return ""

    def _run_dci_command(self, cmd: str, *, timeout: int = 15) -> str:
        """Run a validated read-only shell command inside the repo root."""
        repo = self._resolve_repo_path()
        if not repo:
            return f"Error: repo path '{self.repo_path}' is not in the allowed repos list."

        err = _validate_dci_command(cmd)
        if err:
            return f"Command rejected: {err}"

        logger.debug("[DCI] %s$ %s", repo, cmd)
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                executable="/bin/bash",
                cwd=repo,
                timeout=timeout,
                capture_output=True,
                text=True,
                env={**os.environ, "LC_ALL": "C"},
            )
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
            exit_code = proc.returncode

            if exit_code != 0 and not stdout:
                # rg returns exit code 1 when no matches found — that's normal
                if exit_code == 1 and not stderr:
                    return "(no matches)"
                return f"exit code {exit_code}\n{stderr}" if stderr else f"exit code {exit_code} (no output)"

            result = stdout
            if stderr and exit_code != 0:
                result += f"\n[stderr] {stderr[:500]}"
            return result

        except subprocess.TimeoutExpired:
            return f"[command timed out after {timeout}s]"
        except Exception as e:
            return f"Error running command: {e}"

    def _tool_rg(self, args: dict) -> str:
        pattern = (args.get("pattern") or "").strip()
        flags = (args.get("flags") or "").strip()
        if not pattern:
            return "Error: 'pattern' is required."

        # Build the rg command with safety
        # Always exclude common noise dirs
        excludes = "--glob '!node_modules' --glob '!.git' --glob '!.next' --glob '!dist' --glob '!build' --glob '!.venv'"
        cmd = f"rg {excludes} --no-config --max-count 50 {flags} {shlex.quote(pattern)}"

        return self._run_dci_command(cmd)

    def _tool_shell(self, args: dict) -> str:
        command = (args.get("command") or "").strip()
        if not command:
            return "Error: 'command' is required."
        return self._run_dci_command(command)

    # ------------------------------------------------------------------ #
    # RAG tool implementations                                           #
    # ------------------------------------------------------------------ #
    def _retriever(self):
        if self.retriever is not None:
            return self.retriever
        from rag.retriever import CodebaseRetriever
        return CodebaseRetriever(self.index)

    def _tool_search_code(self, args: dict) -> str:
        query = (args.get("query") or "").strip()
        top_k = min(int(args.get("top_k", 5)), 12)
        if not query:
            return "Error: 'query' is required."
        retriever = self._retriever()
        results = retriever.retrieve_semantic(query, top_k=top_k)
        if not results:
            return (
                "No semantically similar code found. "
                "Try rg() for exact pattern matches or list_files() to browse."
            )
        parts = [f"# Semantic search: '{query}' — {len(results)} results"]
        for i, r in enumerate(results, 1):
            parts.append(
                f"\n[{i}] {r.chunk.file_path} "
                f"(lines {r.chunk.start_line}-{r.chunk.end_line}) — `{r.chunk.name}`"
            )
            if r.relation:
                parts.append(f"  *{r.relation}*")
            parts.append(f"  Score: {r.score:.3f}")
            parts.append("  ```")
            parts.append(r.chunk.source[:2000])
            parts.append("  ```")
        return "\n".join(parts)

    def _tool_get_dependencies(self, args: dict) -> str:
        path = (args.get("path") or "").strip()
        if not path:
            return "Error: 'path' is required."
        retriever = self._retriever()
        results = retriever.retrieve_neighbors([path], top_k=10)
        if not results:
            return (
                f"No dependency neighbors found for: {path}\n"
                "Try: rg('import.*{name}') to find callers manually."
            )

        imports = [r for r in results if "imported" in r.relation]
        callers = [r for r in results if "calls" in r.relation]
        other = [r for r in results if r not in imports and r not in callers]

        parts = [f"# Dependency graph — {path}"]
        if callers:
            parts.append("\n## Files that call/import this file:")
            for r in callers[:6]:
                parts.append(f"- `{r.chunk.file_path}` — {r.relation}")
                parts.append("  ```")
                parts.append(r.chunk.source[:400])
                parts.append("  ```")
        if imports:
            parts.append("\n## Files this one calls/imports:")
            for r in imports[:6]:
                parts.append(f"- `{r.chunk.file_path}` — {r.relation}")
                parts.append("  ```")
                parts.append(r.chunk.source[:400])
                parts.append("  ```")
        if other:
            parts.append("\n## Other neighbors:")
            for r in other[:5]:
                parts.append(f"- `{r.chunk.file_path}` — {r.relation}")
        return "\n".join(parts)

    # ------------------------------------------------------------------ #
    # Shared tool implementations                                        #
    # ------------------------------------------------------------------ #
    def _tool_read_file(self, args: dict) -> str:
        path = (args.get("path") or "").strip()
        start_line = args.get("start_line")
        end_line = args.get("end_line")
        if not path:
            return "Error: 'path' is required."

        # Try DCI first — read the live file from disk
        repo = self._resolve_repo_path()
        if repo:
            abs_path = Path(repo) / path
            if abs_path.exists() and abs_path.is_file():
                try:
                    lines = abs_path.read_text(errors="replace").splitlines()
                    total = len(lines)
                    s = (start_line or 1) - 1
                    e = end_line or total
                    selected = lines[max(0, s):min(e, total)]
                    header = f"# {path} (lines {s+1}-{min(e, total)} of {total})"
                    return f"{header}\n```\n" + "\n".join(selected) + "\n```"
                except Exception as exc:
                    return f"Error reading {path}: {exc}"

        # Fallback: read from index
        chunks = [c for c in self.index.chunks if c.file_path == path]
        chunks.sort(key=lambda c: c.start_line)
        if not chunks:
            return (
                f"File not found: {path}\n"
                "Hint: use list_files or shell('find . -name \"filename\"') to discover files."
            )
        if start_line is not None or end_line is not None:
            chunks = [
                c for c in chunks
                if (start_line is None or c.end_line >= start_line)
                and (end_line is None or c.start_line <= end_line)
            ]
        parts = [f"# File: {path} ({len(chunks)} chunk(s)) [from index]"]
        for c in chunks:
            parts.append(f"\n## {c.chunk_type}: {c.name} (lines {c.start_line}-{c.end_line})")
            parts.append("```")
            parts.append(c.source)
            parts.append("```")
        return "\n".join(parts)

    def _tool_list_files(self, args: dict) -> str:
        pattern = (args.get("pattern") or "").strip().lower()
        limit = min(int(args.get("limit", 30)), 80)

        # Try DCI first — live file listing
        repo = self._resolve_repo_path()
        if repo:
            exclude_dirs = {"node_modules", ".git", ".next", "dist", "build", ".venv", "__pycache__", ".mypy_cache"}
            all_files: list[str] = []
            for root, dirs, files in os.walk(repo):
                dirs[:] = [d for d in dirs if d not in exclude_dirs]
                for fname in files:
                    rel = os.path.relpath(os.path.join(root, fname), repo)
                    all_files.append(rel)
            all_files.sort()
            filtered = [f for f in all_files if pattern in f.lower()] if pattern else all_files
            parts = [f"# Files ({len(filtered)} matched, {len(all_files)} total in repo)"]
            for f in filtered[:limit]:
                parts.append(f"- {f}")
            if len(filtered) > limit:
                parts.append(f"\n… {len(filtered) - limit} more. Use a tighter pattern or rg -l to find specific files.")
            if not filtered:
                parts.append("No files matched. Try a broader pattern or rg -l 'search term'.")
            return "\n".join(parts)

        # Fallback: index
        all_files_idx = sorted({c.file_path for c in self.index.chunks})
        filtered = [f for f in all_files_idx if pattern in f.lower()] if pattern else all_files_idx
        parts = [f"# Indexed files ({len(filtered)} matched, {len(all_files_idx)} total)"]
        for f in filtered[:limit]:
            parts.append(f"- {f}")
        if len(filtered) > limit:
            parts.append(f"\n… {len(filtered) - limit} more.")
        return "\n".join(parts)

    # ------------------------------------------------------------------ #
    # Synthesis fallback                                                  #
    # ------------------------------------------------------------------ #
    def _synthesise_from_history(
        self,
        messages: list[dict],
        issue_key: str,
        title: str,
        url: str,
        description: str,
    ) -> str:
        """Send a fresh, minimal context to the LLM asking it to write a plan
        from a compact summary of what was explored — avoids the tool-use-mode
        contamination of the full message history.
        """
        # Collect what the agent actually looked at
        files_read: list[str] = []
        searches: list[str] = []
        tool_results: list[str] = []

        for msg in messages:
            if msg.get("role") == "tool":
                content = msg.get("content", "")
                # Grab first 300 chars of each tool result as a snippet
                snippet = _strip_tool_call_xml(content)[:300].strip()
                if snippet:
                    tool_results.append(snippet)
            if msg.get("role") == "assistant":
                for tc in (msg.get("tool_calls") or []):
                    fn = tc.get("function", {})
                    name = fn.get("name", "")
                    raw = fn.get("arguments", "{}")
                    try:
                        args = json.loads(raw) if isinstance(raw, str) else raw
                    except Exception:
                        args = {}
                    if name == "read_file":
                        path = args.get("path", "")
                        if path:
                            files_read.append(path)
                    elif name in ("rg", "shell"):
                        cmd = args.get("pattern") or args.get("command", "")
                        if cmd:
                            searches.append(f"{name}: {cmd[:120]}")
                    elif name == "search_code":
                        q = args.get("query", "")
                        if q:
                            searches.append(f"search_code: {q}")

        exploration_summary = ""
        if files_read:
            unique_files = list(dict.fromkeys(files_read))
            exploration_summary += f"Files read ({len(unique_files)}):\n"
            exploration_summary += "\n".join(f"  - {f}" for f in unique_files[:20])
            exploration_summary += "\n\n"
        if searches:
            exploration_summary += f"Searches run ({len(searches)}):\n"
            exploration_summary += "\n".join(f"  - {s}" for s in searches[:15])
            exploration_summary += "\n\n"
        if tool_results:
            exploration_summary += "Key findings from tool results:\n"
            for r in tool_results[:6]:
                exploration_summary += f"---\n{r}\n"

        synth_messages = [
            {
                "role": "system",
                "content": (
                    "You are a senior software engineer. "
                    "Based on an agent\'s codebase exploration, write a concrete implementation plan."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"## Ticket: {issue_key} — {title}\n"
                    f"URL: {url}\n\n"
                    f"## Description\n{description}\n\n"
                    f"## What the agent explored\n{exploration_summary}\n"
                    "## Task\n"
                    "Write the implementation plan. "
                    "Output a short summary paragraph then this JSON block:\n"
                    "```json\n"
                    '{"status": "ready|needs_info|human_required|blocked", '
                    '"files_to_change": [{"path": "...", "reason": "..."}], '
                    '"steps": ["..."], "risks": ["..."], "validation": ["..."]}\n'
                    "```"
                ),
            },
        ]
        logger.info("[agent-loop] synthesis call — %d files, %d searches", len(files_read), len(searches))
        # Use no-tools call — fresh context, no tool history, model responds cleanly
        result = self._call_llm_no_tools(synth_messages)
        content = _strip_tool_call_xml(result.get("content", "") or "")
        logger.info("[agent-loop] synthesis response length: %d chars", len(content))
        if content:
            logger.debug("[agent-loop] synthesis preview: %s", content[:300])
        return content

    # ------------------------------------------------------------------ #
    # Prompt construction                                                  #
    # ------------------------------------------------------------------ #
    def _build_initial_context(
        self, issue_key: str, title: str, url: str, description: str
    ) -> list[dict[str, str]]:
        system_prompt = """You are a senior software engineer at a product company. \
You receive Linear tickets and produce concrete implementation plans that a developer can follow immediately.

## Two-phase exploration

**Turn 1 — Orient with RAG**
You have access to semantic search (search_code) and a dependency graph (get_dependencies). \
Use these to quickly identify which area of the codebase is relevant — the right directory, \
the key component, the relevant API route. Treat this as a compass, not a map.

**Turns 2 and beyond — DCI only**
RAG tools are gone. You now have specific file paths and symbol names. Use ripgrep and shell \
commands to go deep: trace callers, read implementations, follow imports, check types. \
Don't stop until you've read enough real code to write a plan a developer won't need to guess at.

## DCI tool guide

**rg(pattern, flags?)** — ripgrep. Your primary tool from turn 2 onwards.
- `rg('MyComponent')` — find every usage across the codebase
- `rg('import.*MyComponent', '--type ts')` — find where it's imported
- `rg('export', '-g "*/campaigns/*.tsx" -l')` — list files in a dir that export things
- `rg('functionName', '-C 5')` — see 5 lines of context around each match
- `rg('TODO|FIXME', '-g "*/relevant/path/*"')` — find known issues in the area

**shell(command)** — for everything else (find, cat, head, ls, wc, sed).
- `shell('find . -name "*.tsx" -path "*/campaigns/*"')` — locate files by name/path
- `shell('head -120 frontend/src/app/campaigns/page.tsx')` — read top of a file
- `shell('cat backend/routes/api.py')` — read an entire short file
- `shell('ls frontend/src/app/campaigns/')` — see what's in a directory

**read_file(path, start_line?, end_line?)** — read a specific line range when you know exactly where to look.

**list_files(pattern?)** — browse the file tree when you need to orient.

## What a good plan looks like
- **Names actual files and functions** — never say "the campaigns component", say `frontend/src/app/campaigns/page.tsx`
- **Follows existing patterns** — read similar features before suggesting how to implement. Match the code style.
- **Minimal scope** — change as little as possible to ship the ticket. Flag scope creep.
- **Honest about risks** — specific risks tied to this change, not generic boilerplate warnings
- **Concrete validation** — steps a developer can actually run: `npm run test`, a specific curl, a UI interaction

## Status
- **ready** — you've read enough code to write a complete, specific plan
- **needs_info** — the ticket is too vague; state exactly what's missing
- **human_required** — needs an architectural decision or significant product judgment
- **blocked** — a hard dependency or conflict prevents implementation; name it"""

        repo_hint = (
            f"\nRepo root: `{self.repo_path}`\n"
            if self.repo_path
            else ""
        )

        user_msg = (
            f"## Ticket: {issue_key}\n"
            f"- **Title**: {title}\n"
            f"- **URL**: {url}\n"
            f"{repo_hint}"
            f"\n## Description\n{description}\n\n"
            "## Task\nExplore the codebase using the tools above, then write a concrete implementation plan."
        )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]

    def _file_extensions(self) -> list[str]:
        exts = sorted({Path(c.file_path).suffix for c in self.index.chunks if Path(c.file_path).suffix})
        return exts[:8]

    # ------------------------------------------------------------------ #
    # Plan extraction                                                      #
    # ------------------------------------------------------------------ #
    def _parse_plan(self, raw: str, issue_key: str, title: str, url: str) -> Plan:
        json_block = None
        if "```json" in raw:
            json_str = raw.split("```json", 1)[1].split("```", 1)[0].strip()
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
        summary = raw.split("```json", 1)[0].strip() if "```json" in raw else raw.strip()
        if len(summary) > 800:
            summary = summary[:800] + " … (truncated)"

        return Plan(
            ticket_key=issue_key,
            ticket_title=title,
            ticket_url=url,
            summary=summary,
            files_to_change=json_block.get("files_to_change", []) if json_block else [],
            implementation_steps=json_block.get("steps", []) if json_block else [],
            risks=json_block.get("risks", []) if json_block else [],
            validation_steps=json_block.get("validation", []) if json_block else [],
            questions=json_block.get("questions", []) if json_block else [],
            raw_response=raw,
            status=status,
        )
