"""Extract dependency graphs from source files using tree-sitter."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Optional

from .graph import DepGraph, FileNode, DepEdge


# Mapping: file extension -> tree-sitter language name
EXT_TO_LANG = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "jsx",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
}

# Symbols we track from each file (public API surface)
_PUBLIC_RE = re.compile(r"^(def|class|async def|export (default )?(function|class|const|let|var))\\s+(\\w+)", re.MULTILINE)


def _try_tree_sitter(path: Path, content: str) -> Optional[FileNode]:
    """Use tree-sitter to extract imports, calls, and exports."""
    try:
        import tree_sitter_language as tsl
    except ImportError:
        return None

    ext = path.suffix.lower()
    lang_name = EXT_TO_LANG.get(ext)
    if not lang_name:
        return None

    try:
        lang = tsl.get_language(lang_name)
        parser = tsl.get_parser(lang_name)
    except Exception:
        return None

    try:
        tree = parser.parse_bytes(content.encode("utf-8"))
    except Exception:
        return None

    imports: list[str] = []
    calls: list[str] = []
    references: list[str] = []
    exported: list[str] = []

    def walk(node):
        # Import / require statements
        if node.type.endswith("_import_statement") or node.type.endswith("_import_clause"):
            text = _text(content, node)
            # Extract the imported module path
            for child in node.children:
                if child.type == "dotted_name":
                    imports.append(_text(content, child).strip().strip("\"").strip("'"))
        elif node.type == "import_statement":
            for child in node.children:
                if child.type == "dotted_name":
                    imports.append(_text(content, child).strip().strip("\"").strip("'"))
                elif child.type == "import_clause":
                    # import { a, b } from "mod"
                    for imp_child in child.children:
                        if imp_child.type == "dotted_name":
                            imports.append(_text(content, imp_child).strip().strip("\"").strip("'"))
        elif node.type == "import_from_statement":
            mod = ""
            for child in node.children:
                if child.type in ("dotted_name", "module_path"):
                    mod = _text(content, child).strip().strip("\"").strip("'")
                elif child.type == "import_clause":
                    for imp_child in child.children:
                        if imp_child.type == "dotted_name":
                            sym = _text(content, imp_child).strip()
                            references.append(sym)
            if mod:
                imports.append(mod)

        # Python-specific imports
        elif node.type == "import_from":
            mod_text = _text(content, node)
            m = re.search(r"from (\\S+) import", mod_text)
            if m:
                imports.append(m.group(1).strip().strip("\"").strip("'"))
        elif node.type == "import_name":
            mod_text = _text(content, node)
            m = re.search(r"import (\\S+)", mod_text)
            if m:
                imports.append(m.group(1).strip().strip("\"").strip("'"))

        # Function / method calls -> collect the call name for reference
        elif node.type == "call_expression":
            func = node.child_by_field_name("function") or node.children[0] if node.children else None
            if func:
                # Get the name
                name_text = _text(content, func).split(".")[-1].split("(")[0].strip()
                if name_text and re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", name_text):
                    calls.append(name_text)

        # exported names: function/class defs, module-level exports
        elif node.type in ("function_definition", "class_definition"):
            name_node = node.child_by_field_name("name")
            if name_node:
                exported.append(_text(content, name_node).strip())

        for child in node.children:
            walk(child)

    try:
        walk(tree.root_node)
    except Exception:
        pass

    # Also extract exported names via regex as fallback
    if not exported:
        exported = [m.group(1) for m in _PUBLIC_RE.finditer(content) if m.group(1)]

    return FileNode(
        path=str(path),
        imports=imports,
        calls=calls,
        references=references,
        exported_names=exported,
    )


def _text(content: str, node) -> str:
    return content[node.start_byte:node.end_byte]


def build_dep_graph(repo_path: str, file_paths: list[str]) -> DepGraph:
    """Build a dependency graph for all given files in a repo."""
    repo = Path(repo_path)
    graph = DepGraph(repo_path=repo_path)

    # First pass: parse all files
    nodes: dict[str, FileNode] = {}
    for rel_path in file_paths:
        abs_path = repo / rel_path
        if not abs_path.exists():
            continue
        try:
            content = abs_path.read_text(errors="replace")
        except Exception:
            continue

        node = _try_tree_sitter(rel_path, content)
        if node is None:
            # Fallback: regex-based extraction
            node = _fallback_extract(rel_path, content)
        nodes[rel_path] = node

    # Second pass: resolve "from X import Y" -> link X as an import target
    # Build a lookup: exported name -> file that exports it
    name_to_file: dict[str, list[str]] = {}
    for fpath, node in nodes.items():
        for name in node.exported_names:
            name_to_file.setdefault(name, []).append(fpath)

    # Third pass: build caller edges by matching call expressions to exported names
    edges: list[DepEdge] = []
    for fpath, node in nodes.items():
        for called_name in node.calls:
            for target in name_to_file.get(called_name, []):
                if target != fpath:
                    edges.append(DepEdge(
                        src=fpath, dst=target, kind="calls",
                        symbol=called_name,
                    ))
                    nodes[target].callers.append(fpath)

    # Import edges
    for fpath, node in nodes.items():
        for imp in node.imports:
            # Try to resolve to actual file paths
            resolved = _resolve_import(imp, fpath, set(nodes.keys()))
            for target in resolved:
                edges.append(DepEdge(
                    src=fpath, dst=target, kind="imports",
                    symbol=imp,
                ))

    graph.nodes = nodes
    graph.edges = edges
    return graph


def _resolve_import(module: str, from_file: str, all_files: set[str]) -> list[str]:
    """Resolve a Python/TS module name to matching file paths in the repo."""
    candidates: set[str] = set()
    mod_clean = module.replace(".", "/").strip("/")
    
    for fpath in all_files:
        if fpath.endswith(mod_clean + ".py") or fpath.endswith(mod_clean + ".ts") or fpath.endswith(mod_clean + ".tsx"):
            candidates.add(fpath)
        elif mod_clean in fpath:
            candidates.add(fpath)
    
    return list(candidates)[:5]  # Limit to avoid bloat


def _fallback_extract(rel_path: str, content: str) -> FileNode:
    """Regex fallback for files tree-sitter can't parse."""
    imports: list[str] = []
    calls: list[str] = []
    references: list[str] = []

    for m in re.finditer(r'^(?:from\s+(\S+)\s+import|import\s+(\S+))', content, re.MULTILINE):
        mod = m.group(1) or m.group(2) or ""
        mod = mod.strip().strip("\"").strip("'")
        if mod:
            imports.append(mod.split(".")[0])

    for m in re.finditer(r'\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', content):
        calls.append(m.group(1))

    # Don't duplicate
    calls = list(dict.fromkeys(calls))[:200]

    exported = [m.group(1) for m in _PUBLIC_RE.finditer(content)]

    return FileNode(
        path=rel_path,
        imports=list(dict.fromkeys(imports))[:50],
        calls=calls,
        references=references,
        exported_names=exported,
    )
