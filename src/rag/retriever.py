"""RAG + DCI retriever — semantic search + dependency graph expansion."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as _np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

import logging
_log = logging.getLogger("linear-agent.retriever")
from .indexer import IndexerResult, CodeChunk, HAS_OPENAI
try:
    from openai import OpenAI as _OpenAI
    _HAS_OPENAI_CLIENT = True
except ImportError:
    _HAS_OPENAI_CLIENT = False
from .graph import DepGraph, FileNode


@dataclass
class RetrievalResult:
    """A single retrieved chunk with metadata."""
    chunk: CodeChunk
    score: float
    source: str = "semantic"  # "semantic" | "neighbor:imports" | "neighbor:calls" | "neighbor:callers"
    hop_distance: int = 0
    relation: str = ""  # e.g. "imported by FRO-154/page.tsx"

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.chunk.file_path,
            "chunk_type": self.chunk.chunk_type,
            "name": self.chunk.name,
            "start_line": self.chunk.start_line,
            "end_line": self.chunk.end_line,
            "source": self.chunk.source[:300],
            "score": round(self.score, 4),
            "retrieval_source": self.source,
            "hop_distance": self.hop_distance,
            "relation": self.relation,
        }


class CodebaseRetriever:
    """DCI-enhanced code retriever.
    
    Retrieval strategy:
    1. Semantic search: top_k chunks by embedding similarity
    2. Graph expansion: 1-hop neighbors via imports / call-graph
    3. Fuse + dedupe: combine and rank
    """

    def __init__(self, index: IndexerResult) -> None:
        self.index = index
        self.dep_graph: DepGraph | None = None
        self._embeddings: Any = None  # (N, D) numpy array or list

        # Load dep graph if path is set
        if index.dep_graph_path and Path(index.dep_graph_path).exists():
            self.dep_graph = DepGraph.load(index.dep_graph_path)

        self._ensure_embeddings()

    def _ensure_embeddings(self) -> None:
        """Materialize embeddings as a matrix for fast cosine search."""
        embedded = [c for c in self.index.chunks if c.embedding is not None]
        if not embedded:
            return
        if HAS_NUMPY:
            self._embeddings = _np.array([c.embedding for c in embedded], dtype=_np.float32)
        else:
            self._embeddings = [c.embedding for c in embedded]
        self._embedded_chunks = embedded

    # ------------------------------------------------------------------ #
    # Semantic search (cosine similarity)                                 #
    # ------------------------------------------------------------------ #
    def retrieve_semantic(self, query: str, top_k: int = 8) -> list[RetrievalResult]:
        """Find top-k most similar code chunks."""
        if self._embeddings is None or (HAS_NUMPY and len(self._embeddings) == 0) or (not HAS_NUMPY and len(self._embeddings) == 0):
            return []

        # Embed the query using the same endpoint
        query_vec = self._embed_query(query)

        scores = self._cosine_scores(query_vec, self._embeddings)
        # Top-k indices
        if HAS_NUMPY:
            top_indices = _np.argsort(-scores)[:top_k]
        else:
            indexed = sorted(enumerate(scores), key=lambda x: -x[1])[:top_k]
            top_indices = [i for i, _ in indexed]

        results = []
        for idx in top_indices:
            chunk = self._embedded_chunks[idx]
            score = float(scores[idx]) if HAS_NUMPY else float(scores[idx][1])
            results.append(RetrievalResult(
                chunk=chunk,
                score=score,
                source="semantic",
                hop_distance=0,
            ))
        return results

    def _embed_query(self, query: str) -> Any:
        """Embed a query string using the local endpoint."""
        base_url = os.environ.get("LUCAS_EMBEDDING_URL", "http://100.103.35.49:8001/v1")
        model = os.environ.get("LUCAS_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")
        api_key = os.environ.get("LUCAS_API_KEY", "lm-studio")

        if not HAS_OPENAI or not _HAS_OPENAI_CLIENT:
            # Fallback: return zeros (retrieval degrades gracefully)
            dim = len(self._embedded_chunks[0].embedding) if self._embedded_chunks else 1024
            if HAS_NUMPY:
                return _np.zeros(dim, dtype=_np.float32)
            return [0.0] * dim

        try:
            client = _OpenAI(base_url=base_url, api_key=api_key)
            resp = client.embeddings.create(model=model, input=[query[:4096]])
            emb = resp.data[0].embedding
            if HAS_NUMPY:
                return _np.array(emb, dtype=_np.float32)
            return emb
        except Exception as e:
            _log.warning("[retriever] Query embed failed: %s", e)
            dim = len(self._embedded_chunks[0].embedding) if self._embedded_chunks else 1024
            if HAS_NUMPY:
                return _np.zeros(dim, dtype=_np.float32)
            return [0.0] * dim

    def _cosine_scores(self, query_vec: Any, matrix: Any) -> Any:
        """Compute cosine similarity between query and all vectors."""
        if HAS_NUMPY and isinstance(query_vec, _np.ndarray) and isinstance(matrix, _np.ndarray):
            q_norm = _np.linalg.norm(query_vec)
            if q_norm == 0:
                return _np.zeros(len(matrix))
            m_norms = _np.linalg.norm(matrix, axis=1)
            safe = _np.where(m_norms == 0, 1e-9, m_norms)
            return _np.dot(matrix, query_vec) / (safe * q_norm)
        # Pure Python fallback
        scores = []
        q = list(query_vec)
        q_norm = sum(x * x for x in q) ** 0.5 or 1e-9
        for row in matrix:
            r = list(row)
            dot = sum(a * b for a, b in zip(q, r))
            r_norm = sum(x * x for x in r) ** 0.5 or 1e-9
            scores.append(dot / (q_norm * r_norm))
        return scores

    # ------------------------------------------------------------------ #
    # Dependency graph expansion (DCI)                                    #
    # ------------------------------------------------------------------ #
    def retrieve_neighbors(self, seed_paths: list[str], top_k: int = 8) -> list[RetrievalResult]:
        """Expand from seed file paths via dependency graph.
        
        Returns chunks from:
        - Files directly imported BY the seed
        - Files that IMPORT the seed (callers)
        - 1-hop out to imports-of-imports
        """
        if self.dep_graph is None:
            return []

        # Collect all neighbor files
        neighbor_files: dict[str, tuple[int, str]] = {}  # path -> (hop, relation)
        for seed in seed_paths:
            neighbors = self.dep_graph.get_neighbors(seed, hops=1)
            for nb in neighbors:
                nb_node = self.dep_graph.nodes.get(nb)
                if not nb_node:
                    continue
                # Determine the relationship
                if seed in nb_node.callers:
                    rel = f"calls {Path(seed).name}"
                    neighbor_files[nb] = (1, rel)
                elif nb in [imp for p, n in self.dep_graph.nodes.items() if p == seed for imp in n.imports]:
                    rel = f"imported by {Path(seed).name}"
                    neighbor_files[nb] = (1, rel)
                else:
                    neighbor_files[nb] = (1, "related")

        # Fetch chunks from neighbor files
        results: list[RetrievalResult] = []
        seen_chunks: set[str] = set()

        for nb_path, (hop, rel) in neighbor_files.items():
            nb_chunks = [c for c in self.index.chunks if c.file_path == nb_path]
            # Prefer function/method/class chunks over blocks
            nb_chunks.sort(key=lambda c: (
                0 if c.chunk_type in ("function", "method", "class") else 1,
                -c.start_line,
            ))
            for chunk in nb_chunks[:top_k]:
                chunk_hash = f"{chunk.file_path}:{chunk.start_line}-{chunk.end_line}"
                if chunk_hash in seen_chunks:
                    continue
                seen_chunks.add(chunk_hash)
                # Use whatever embedding it has for scoring, or default 0
                has_emb = chunk.embedding is not None
                score = 0.6 if has_emb else 0.3  # Fixed score for graph-expanded results
                source = "neighbor:calls" if "calls" in rel else (
                    "neighbor:callers" if "imported" in rel else "neighbor"
                )
                results.append(RetrievalResult(
                    chunk=chunk,
                    score=score,
                    source=source,
                    hop_distance=hop,
                    relation=rel,
                ))
                if len(results) >= top_k * 2:
                    break

        return results

    # ------------------------------------------------------------------ #
    # Combined retrieval                                                  #
    # ------------------------------------------------------------------ #
    def retrieve(self, query: str, top_k: int = 8) -> list[RetrievalResult]:
        """Hybrid DCI retrieval: semantic + graph expansion.
        
        1. Semantic top_k results
        2. 1-hop graph expansion around the top semantic results' file paths
        3. Merge, dedupe, sort by score
        """
        # Step 1: Semantic
        semantic = self.retrieve_semantic(query, top_k=top_k)

        # Step 2: Graph expansion from top semantic file paths
        seed_paths = list(dict.fromkeys(r.chunk.file_path for r in semantic[:top_k]))
        neighbors = self.retrieve_neighbors(seed_paths, top_k=top_k)

        # Step 3: Merge (avoid dupes by file+line range)
        seen: set[str] = set()
        merged: list[RetrievalResult] = []

        def add_result(r: RetrievalResult) -> None:
            key = f"{r.chunk.file_path}:{r.chunk.start_line}-{r.chunk.end_line}"
            if key in seen:
                return
            seen.add(key)
            merged.append(r)

        for r in semantic:
            add_result(r)
        for r in neighbors:
            # Boost score if it overlaps with semantic results
            if any(r.chunk.file_path == s.chunk.file_path for s in semantic):
                r.score = max(r.score, 0.7)
            add_result(r)

        # Sort by score desc
        merged.sort(key=lambda r: -r.score)
        return merged[:top_k * 2]

    # ------------------------------------------------------------------ #
    # Context formatting for the LLM                                       #
    # ------------------------------------------------------------------ #
    def format_context(self, query: str, top_k: int = 12) -> str:
        """Format DCI context for the LLM planner.
        
        Returns:
            Structured markdown with sections:
            - Semantically relevant code
            - Dependency neighbors (imports / callers)
        """
        results = self.retrieve(query, top_k=top_k)

        if not results:
            return "(No relevant code found in indexed repo.)"

        # Group by source
        semantic = [r for r in results if r.source == "semantic"]
        neighbors = [r for r in results if r.source != "semantic"]

        sections: list[str] = []

        if semantic:
            sections.append("## Semantically Relevant Code")
            for i, r in enumerate(semantic, 1):
                sections.append(f"\n### [{i}] {r.chunk.file_path} (lines {r.chunk.start_line}-{r.chunk.end_line}) — `{r.chunk.name}`")
                if r.relation:
                    sections.append(f"*relationship: {r.relation}*")
                sections.append(f"```{_lang_to_tag(r.chunk.language)}")
                sections.append(r.chunk.source[:800])  # Cap per chunk to keep prompt small for local model
                sections.append("```")

        if neighbors:
            sections.append("\n## Dependency Context (DCI: imports / call chain)")
            for i, r in enumerate(neighbors, 1):
                sections.append(f"\n### [{i}] {r.chunk.file_path} (lines {r.chunk.start_line}-{r.chunk.end_line}) — `{r.chunk.name}`")
                sections.append(f"*via: {r.source} ({r.relation})*")
                sections.append(f"```{_lang_to_tag(r.chunk.language)}")
                sections.append(r.chunk.source[:400])
                sections.append("```")

        # File manifest
        sections.append("\n---")
        sections.append(f"Files referenced: {', '.join(dict.fromkeys(r.chunk.file_path for r in results))[:300]}")

        return "\n".join(sections)


def _lang_to_tag(lang: str) -> str:
    return {
        "python": "python",
        "typescript": "typescript",
        "tsx": "tsx",
        "javascript": "javascript",
        "jsx": "jsx",
        "go": "go",
        "rust": "rust",
        "ruby": "ruby",
    }.get(lang, "text")
