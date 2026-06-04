"""Tree-sitter DCI indexer — AST-aware code chunking + dependency graph + embeddings."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

# ------------------------------------------------------------------ #
# Optional deps                                                       #
# ------------------------------------------------------------------ #
try:
    import numpy as _np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import tree_sitter_language as tsl
    HAS_TSL = True
except ImportError:
    HAS_TSL = False

try:
    from openai import OpenAI as _OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

import logging
_log = logging.getLogger("linear-agent.indexer")


# ------------------------------------------------------------------ #
# Config                                                              #
# ------------------------------------------------------------------ #
LANG_MAP = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "jsx",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
}

# Size hints (lines) for chunking targets
CHUNK_SIZES = {
    "python": (80, 150),
    "typescript": (60, 120),
    "tsx": (60, 120),
    "javascript": (60, 120),
    "jsx": (60, 120),
    "go": (80, 160),
    "rust": (80, 160),
    "ruby": (60, 120),
    "default": (80, 150),
}

# ------------------------------------------------------------------ #
# Data classes                                                         #
# ------------------------------------------------------------------ #
@dataclass
class CodeChunk:
    file_path: str          # relative to repo root
    chunk_type: str         # function | method | class | module | block
    name: str               # function/class/module name
    start_line: int
    end_line: int
    source: str             # the actual code text
    language: str
    imports: list[str] = field(default_factory=list)
    docstring: str = ""
    embedding: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.source.encode()).hexdigest()[:16]


@dataclass
class IndexerResult:
    repo_path: str
    repo_hash: str
    chunk_count: int
    file_count: int
    chunks: list[CodeChunk] = field(default_factory=list)
    indexed_files: list[str] = field(default_factory=list)
    skipped_files: list[str] = field(default_factory=list)
    dep_graph_path: str = ""
    embedded_count: int = 0
    embed_skipped: int = 0
    created_at: str = ""
    
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Convert CodeChunks
        d["chunks"] = [c.to_dict() for c in self.chunks]
        return d

    def save(self, indices_dir: str | Path | None = None) -> Path:
        self.created_at = __import__("datetime").datetime.now().isoformat()
        idx_path = (
            Path(indices_dir) / f"{self.repo_hash}.json"
            if indices_dir
            else self.index_path
        )
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        # Serialize: convert numpy arrays to lists
        data = self.to_dict()
        if HAS_NUMPY:
            for c in data["chunks"]:
                emb = c.get("embedding")
                if emb is not None and hasattr(emb, "tolist"):
                    c["embedding"] = emb.tolist()
        idx_path.write_text(json.dumps(data, indent=2))
        return idx_path

    @property
    def index_path(self) -> Path:
        return Path(f"/home/ubuntu/lucas-agent/data/indices/{self.repo_hash}.json")

    @classmethod
    def load(cls, path: str | Path) -> IndexerResult:
        data = json.loads(Path(path).read_text())
        result = cls(
            repo_path=data["repo_path"],
            repo_hash=data["repo_hash"],
            chunk_count=data["chunk_count"],
            file_count=data["file_count"],
            indexed_files=data.get("indexed_files", []),
            skipped_files=data.get("skipped_files", []),
            dep_graph_path=data.get("dep_graph_path", ""),
            embedded_count=data.get("embedded_count", 0),
            embed_skipped=data.get("embed_skipped", 0),
            created_at=data.get("created_at", ""),
        )
        for cd in data.get("chunks", []):
            emb = cd.get("embedding")
            if emb is not None and HAS_NUMPY:
                emb = _np.array(emb, dtype=_np.float32)
            chunk = CodeChunk(
                file_path=cd["file_path"],
                chunk_type=cd["chunk_type"],
                name=cd["name"],
                start_line=cd["start_line"],
                end_line=cd["end_line"],
                source=cd["source"],
                language=cd.get("language", ""),
                imports=cd.get("imports", []),
                docstring=cd.get("docstring", ""),
                embedding=emb,
            )
            result.chunks.append(chunk)
        return result


# ------------------------------------------------------------------ #
# Tree-sitter chunking                                                 #
# ------------------------------------------------------------------ #
def _get_language(ext: str) -> str | None:
    return LANG_MAP.get(ext.lower())


def _chunk_size(lang: str) -> tuple[int, int]:
    return CHUNK_SIZES.get(lang, CHUNK_SIZES["default"])


def _parse_python(content: str, file_path: str) -> list[CodeChunk]:
    """Chunk a Python file by function/method/class boundaries."""
    chunks: list[CodeChunk] = []
    lines = content.splitlines(True)
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return _fallback_chunk(content, file_path, "python")

    # Module docstring
    docstring = ast.get_docstring(tree) or ""

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
            start = node.lineno
            end = node.end_lineno or start + 1
            source = "".join(lines[start - 1:end])
            # Find the dedent to get just the function
            source = _dedent_to_class_or_module(source, lines, start - 1)
            imports = _extract_imports(tree)
            chunk_docstring = ast.get_docstring(node) or ""
            chunks.append(CodeChunk(
                file_path=file_path,
                chunk_type="function",
                name=node.name,
                start_line=start,
                end_line=end,
                source=source,
                language="python",
                imports=imports,
                docstring=chunk_docstring,
            ))
        elif isinstance(node, ast.ClassDef):
            start = node.lineno
            end = node.end_lineno or start + 1
            source = "".join(lines[start - 1:end])
            chunk_docstring = ast.get_docstring(node) or ""
            # Also extract its methods as separate chunks
            for item in node.body:
                if isinstance(item, ast.FunctionDef) or isinstance(item, ast.AsyncFunctionDef):
                    m_start = item.lineno
                    m_end = item.end_lineno or m_start + 1
                    m_source = "".join(lines[m_start - 1:m_end])
                    m_docstring = ast.get_docstring(item) or ""
                    imports = _extract_imports(tree)
                    chunks.append(CodeChunk(
                        file_path=file_path,
                        chunk_type="method",
                        name=f"{node.name}.{item.name}",
                        start_line=m_start,
                        end_line=m_end,
                        source=m_source,
                        language="python",
                        imports=imports,
                        docstring=m_docstring,
                    ))
            # Class-level chunk
            chunks.append(CodeChunk(
                file_path=file_path,
                chunk_type="class",
                name=node.name,
                start_line=start,
                end_line=end,
                source=source,
                language="python",
                docstring=chunk_docstring,
            ))

    if not chunks:
        return _fallback_chunk(content, file_path, "python")

    # Module-level chunk if there's a docstring or early structure
    if docstring or len(chunks) < 3:
        chunks.insert(0, CodeChunk(
            file_path=file_path,
            chunk_type="module",
            name=Path(file_path).stem,
            start_line=1,
            end_line=chunks[0].start_line if chunks else len(lines),
            source="".join(lines[: (chunks[0].start_line - 1) if chunks else len(lines)]),
            language="python",
            docstring=docstring,
        ))

    return chunks


def _dedent_to_class_or_module(source: str, all_lines: list[str], start_idx: int) -> str:
    """Find the dedent point for a function/method."""
    if not source:
        return source
    indent = len(source[0]) - len(source[0].lstrip())
    # Walk backward to find dedent
    for i in range(start_idx - 1, -1, -1):
        line = all_lines[i]
        if line.strip() and not line.startswith(" " * max(indent, 1)):
            return "".join(all_lines[i + 1:start_idx + len(source.splitlines(True))])
    return source


def _extract_imports(tree: ast.AST) -> list[str]:
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module.split(".")[0])
    return list(dict.fromkeys(imports))


def _fallback_chunk(content: str, file_path: str, lang: str) -> list[CodeChunk]:
    """Blank-line-based block chunking as fallback."""
    lines = content.splitlines(True)
    chunks: list[CodeChunk] = []
    current: list[str] = []
    current_start = 1
    size_min, size_max = _chunk_size(lang)

    for i, line in enumerate(lines, 1):
        current.append(line)
        if (line.strip() == "" or i == len(lines)) and len(current) >= size_min:
            source = "".join(current).strip()
            if source:
                chunks.append(CodeChunk(
                    file_path=file_path,
                    chunk_type="block",
                    name=f"block_{len(chunks)+1}",
                    start_line=current_start,
                    end_line=i,
                    source=source,
                    language=lang,
                ))
            current = []
            current_start = i + 1
        elif len(current) >= size_max:
            source = "".join(current).strip()
            if source:
                chunks.append(CodeChunk(
                    file_path=file_path,
                    chunk_type="block",
                    name=f"block_{len(chunks)+1}",
                    start_line=current_start,
                    end_line=i,
                    source=source,
                    language=lang,
                ))
            current = []
            current_start = i + 1

    if current:
        source = "".join(current).strip()
        if source:
            chunks.append(CodeChunk(
                file_path=file_path,
                chunk_type="block",
                name=f"block_{len(chunks)+1}",
                start_line=current_start,
                end_line=len(lines),
                source=source,
                language=lang,
            ))

    return chunks or [CodeChunk(
        file_path=file_path,
        chunk_type="module",
        name=Path(file_path).stem,
        start_line=1,
        end_line=len(lines),
        source=content,
        language=lang,
    )]


# ------------------------------------------------------------------ #
# Main indexing                                                        #
# ------------------------------------------------------------------ #
def index_repo(
    repo_path: str,
    *,
    branch: str | None = None,
    indices_dir: str = "/opt/lucas-agent/data/indices",
    file_extensions: list[str] | None = None,
    exclude_dirs: set[str] | None = None,
    force_reindex: bool = False,
) -> IndexerResult:
    """Index a repo: chunk all source files, build dependency graph.
    
    Args:
        repo_path: Absolute path to the repo root
        indices_dir: Where to save index JSON
        file_extensions: Only index these extensions (default: all known)
        exclude_dirs: Directories to skip
        force_reindex: Re-index even if cache is fresh
    
    Returns:
        IndexerResult with chunks + dep_graph
    """
    repo = Path(repo_path).resolve()
    if not repo.exists():
        raise FileNotFoundError(f"Repo not found: {repo}")

    # Compute repo hash based on path + branch + file mtimes
    repo_hash = _compute_repo_hash(repo, branch=branch)

    # Check for existing index
    idx_path = Path(indices_dir) / f"{repo_hash}.json"
    if idx_path.exists() and not force_reindex:
        existing = IndexerResult.load(str(idx_path))
        # TODO: check git HEAD hash for staleness
        _log.info("[indexer] Using cached index (%d chunks, %d files)", existing.chunk_count, existing.file_count)
        return existing

    if file_extensions is None:
        file_extensions = list(LANG_MAP.keys())

    exts = {e.lower() for e in file_extensions}
    exclude = exclude_dirs or {".git", "node_modules", "__pycache__", ".next", "dist", "build", ".venv", "venv", ".mypy_cache", ".ruff_cache"}

    # Collect files
    all_files: list[str] = []
    skipped: list[str] = []
    for root, dirs, files in os.walk(repo):
        # Prune excluded dirs
        dirs[:] = [d for d in dirs if d not in exclude]
        for fname in files:
            ext = Path(fname).suffix.lower()
            if ext in exts:
                abs_path = Path(root) / fname
                rel = abs_path.relative_to(repo)
                all_files.append(str(rel))
            else:
                skipped.append(str(Path(root) / fname))

    _log.info("[indexer] Found %d source files to index", len(all_files))

    # Chunk all files
    chunks: list[CodeChunk] = []
    indexed_files: list[str] = []
    for rel_path in all_files:
        abs_path = repo / rel_path
        ext = Path(rel_path).suffix.lower()
        lang = _get_language(ext) or "default"
        try:
            content = abs_path.read_text(errors="replace")
        except Exception as e:
            _log.warning("[indexer] Could not read %s: %s", rel_path, e)
            skipped.append(rel_path)
            continue

        if not content.strip():
            skipped.append(rel_path)
            continue

        file_chunks = _chunk_file(content, str(rel_path), lang)
        chunks.extend(file_chunks)
        indexed_files.append(str(rel_path))

    _log.info("[indexer] Generated %d chunks from %d files", len(chunks), len(indexed_files))

    # Build dependency graph
    from .graph_extractor import build_dep_graph
    _log.info("[indexer] Building dependency graph...")
    dep_graph = build_dep_graph(str(repo), indexed_files)
    _log.info("[indexer] Graph: %d nodes, %d edges", len(dep_graph.nodes), len(dep_graph.edges))

    # Save dep graph separately
    dep_graph_path = str(Path(indices_dir) / f"{repo_hash}_graph.json")
    Path(indices_dir).mkdir(parents=True, exist_ok=True)
    dep_graph.save(dep_graph_path)

    result = IndexerResult(
        repo_path=str(repo),
        repo_hash=repo_hash,
        chunk_count=len(chunks),
        file_count=len(indexed_files),
        chunks=chunks,
        indexed_files=indexed_files,
        skipped_files=skipped[:100],  # Keep first 100
        dep_graph_path=dep_graph_path,
    )
    result.save()
    _log.info("[indexer] Saved index to %s", idx_path)
    return result


def _chunk_file(content: str, file_path: str, lang: str) -> list[CodeChunk]:
    """Dispatch to the right chunker based on language."""
    if lang == "python":
        return _parse_python(content, file_path)
    # Future: add tree-sitter parsing for TS/JS/GO/RS
    return _fallback_chunk(content, file_path, lang)


def _compute_repo_hash(repo: Path, branch: str | None = None) -> str:
    """Stable hash based on path + branch + total file count + last mtime."""
    mtimes = []
    for f in repo.rglob("*"):
        if f.is_file() and ".git" not in str(f):
            try:
                mtimes.append(str(f.stat().st_mtime))
            except OSError:
                pass
    branch_hint = branch or _get_repo_branch(repo)
    sig = f"{repo}|{branch_hint}|{len(mtimes)}|{max(mtimes) if mtimes else 0}"
    return hashlib.sha256(sig.encode()).hexdigest()[:16]


def _get_repo_branch(repo: Path) -> str:
    """Detect the current checked-out git branch for a repo."""
    try:
        import subprocess
        out = subprocess.check_output(
            ["git", "branch", "--show-current"],
            cwd=repo,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "main"
    except Exception:
        return "main"


# ------------------------------------------------------------------ #
# Embeddings (using OpenAI-compatible local endpoint)                 #
# ------------------------------------------------------------------ #
def embed_chunks(
    chunks: list[CodeChunk],
    *,
    model: str = "Qwen/Qwen3-Embedding-0.6B",
    base_url: str = "http://100.103.35.49:8001/v1",
    api_key: str = "lm-studio",
    batch_size: int = 64,
) -> list[CodeChunk]:
    """Embed un-embedded chunks using OpenAI-compatible endpoint.
    
    Returns chunks with embedding populated.
    """
    if not chunks:
        return chunks

    already = [c for c in chunks if c.embedding is not None]
    to_embed = [c for c in chunks if c.embedding is None]

    if not to_embed:
        return chunks

    _log.info("[embed] Embedding %d chunks via %s (model=%s)", len(to_embed), base_url, model)
    if not HAS_OPENAI:
        _log.warning("[embed] openai not installed, skipping embeddings")
        return chunks

    client = _OpenAI(base_url=base_url, api_key=api_key)
    embedded: list[CodeChunk] = []

    for batch_start in range(0, len(to_embed), batch_size):
        batch = to_embed[batch_start:batch_start + batch_size]
        inputs = [c.source[:4096] for c in batch]  # Truncate for token limits
        try:
            resp = client.embeddings.create(model=model, input=inputs)
            for i, data in enumerate(resp.data):
                chunk = batch[i]
                emb = data.embedding
                if HAS_NUMPY:
                    emb = _np.array(emb, dtype=_np.float32)
                chunk.embedding = emb
                embedded.append(chunk)
            if batch_start == 0 or (batch_start // batch_size) % 5 == 0:
                _log.info("[embed] %d/%d", batch_start + len(batch), len(to_embed))
        except Exception as e:
            _log.warning("[embed] Batch failed: %s", e)
            # Mark as unembedded, continue
            for c in batch:
                embedded.append(c)
        time.sleep(0.05)  # slight rate limit pause

    _log.info("[embed] Embedded %d/%d chunks", len(embedded), len(to_embed))
    return already + embedded
