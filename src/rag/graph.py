"""Dependency graph extraction from tree-sitter ASTs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


@dataclass
class DepEdge:
    """A directed edge in the dependency graph."""
    src: str       # source file (relative to repo)
    dst: str       # destination file (relative to repo)
    kind: str      # "imports" | "calls" | "references" | "extends" | "type"
    symbol: str = ""   # the specific symbol (function name, class name, etc.)
    line: int = 0

    def to_dict(self) -> dict:
        return {
            "src": self.src,
            "dst": self.dst,
            "kind": self.kind,
            "symbol": self.symbol,
            "line": self.line,
        }


@dataclass
class FileNode:
    """A node in the dependency graph representing one source file."""
    path: str                          # relative to repo
    imports: list[str] = field(default_factory=list)       # imported modules/files
    calls: list[str] = field(default_factory=list)         # called function names
    callers: list[str] = field(default_factory=list)      # files that call into this
    references: list[str] = field(default_factory=list)   # referenced symbols
    exported_names: list[str] = field(default_factory=list)  # public API surface

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DepGraph:
    """Full dependency graph for a codebase.
    
    Stored as:
    - nodes: {file_path: FileNode}
    - edges: list of DepEdge (for serialization / viz)
    """
    repo_path: str
    nodes: dict[str, FileNode] = field(default_factory=dict)
    edges: list[DepEdge] = field(default_factory=list)

    def save(self, path: Path | str) -> None:
        path = Path(path)
        data = {
            "repo_path": self.repo_path,
            "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
            "edges": [e.to_dict() for e in self.edges],
        }
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: Path | str) -> DepGraph:
        path = Path(path)
        data = json.loads(path.read_text())
        graph = cls(repo_path=data.get("repo_path", ""))
        for fpath, nd in data.get("nodes", {}).items():
            graph.nodes[fpath] = FileNode(
                path=nd["path"],
                imports=nd.get("imports", []),
                calls=nd.get("calls", []),
                callers=nd.get("callers", []),
                references=nd.get("references", []),
                exported_names=nd.get("exported_names", []),
            )
        for ed in data.get("edges", []):
            graph.edges.append(DepEdge(**ed))
        return graph

    def get_neighbors(self, file_path: str, hops: int = 1) -> set[str]:
        """Get file paths within `hops` dependency hops of `file_path`."""
        visited = {file_path}
        frontier = {file_path}
        for _ in range(hops):
            next_frontier = set()
            for fp in frontier:
                node = self.nodes.get(fp)
                if not node:
                    continue
                # Files this one imports
                for imp in node.imports:
                    if imp not in visited:
                        visited.add(imp)
                        next_frontier.add(imp)
                # Files that import this one (callers)
                for caller in node.callers:
                    if caller not in visited:
                        visited.add(caller)
                        next_frontier.add(caller)
                # Add directly referenced files
                for ref in node.references:
                    if ref not in visited:
                        visited.add(ref)
                        next_frontier.add(ref)
            frontier = next_frontier
        visited.discard(file_path)
        return visited
