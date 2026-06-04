"""Embed all codebases defined in repos.yaml.

Run from the repo root:
    python3 scripts/embed_all.py [--force] [--repos aii athena ...]

Options:
    --force      Force re-index even if a fresh cache exists
    --repos      Only process the named routers (default: all)
    --dry-run    Print what would be indexed but don't embed
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Make sure src/ is importable when run from repo root or scripts/
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

import yaml
from rag.indexer import index_repo, embed_chunks


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def embed_repo(router: dict, cfg_default: dict, *, force: bool, dry_run: bool) -> None:
    name = router["name"]
    repo_path = router["repo_path"]
    file_extensions = router.get("file_extensions")
    exclude_dirs = set(router.get("exclude_dirs", []))
    indices_dir = cfg_default.get("indices_dir", "/home/ubuntu/lucas-agent/data/indices")
    embedding_model = cfg_default.get("embedding_model", "Qwen/Qwen3-Embedding-0.6B")
    embedding_base_url = cfg_default.get("embedding_base_url", "http://100.103.35.49:8001/v1")
    embedding_api_key = cfg_default.get("embedding_api_key", "lm-studio")

    print(f"\n{'='*64}")
    print(f"  [{name.upper()}]  {repo_path}")
    print(f"{'='*64}")

    if not Path(repo_path).exists():
        print(f"  [SKIP] Path does not exist: {repo_path}")
        return

    if dry_run:
        # Count files only
        exts = {e.lower() for e in (file_extensions or [".py", ".ts", ".tsx", ".js", ".jsx", ".go"])}
        file_count = sum(
            1 for f in Path(repo_path).rglob("*")
            if f.is_file() and f.suffix.lower() in exts
            and not any(part in exclude_dirs for part in f.parts)
        )
        print(f"  [DRY-RUN] Would index ~{file_count} source files")
        return

    t0 = time.perf_counter()

    # ── Step 1: Index (chunking + dep graph) ──────────────────────
    print(f"  [1/2] Indexing (force={force})...")
    idx = index_repo(
        repo_path,
        indices_dir=indices_dir,
        file_extensions=file_extensions,
        exclude_dirs=exclude_dirs,
        force_reindex=force,
    )
    print(f"        {idx.chunk_count} chunks, {idx.file_count} files indexed")

    # ── Step 2: Embed ─────────────────────────────────────────────
    already_embedded = sum(1 for c in idx.chunks if c.embedding is not None)
    to_embed = idx.chunk_count - already_embedded

    if to_embed == 0:
        print(f"  [2/2] All {idx.chunk_count} chunks already embedded — skipping.")
    else:
        print(f"  [2/2] Embedding {to_embed} new chunks"
              f" ({already_embedded} already done)"
              f" via {embedding_base_url}...")
        idx.chunks = embed_chunks(
            idx.chunks,
            model=embedding_model,
            base_url=embedding_base_url,
            api_key=embedding_api_key,
        )
        embedded_now = sum(1 for c in idx.chunks if c.embedding is not None)
        idx.embedded_count = embedded_now
        idx.embed_skipped = idx.chunk_count - embedded_now
        saved_path = idx.save(indices_dir=indices_dir)
        print(f"        Embedded {embedded_now}/{idx.chunk_count} chunks")
        print(f"        Saved → {saved_path}")

    elapsed = time.perf_counter() - t0
    print(f"  Done in {elapsed:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed all codebases for Lucas Agent RAG + DCI")
    parser.add_argument("--force", action="store_true", help="Force re-index even if cache exists")
    parser.add_argument("--repos", nargs="*", metavar="NAME", help="Only process these router names")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without embedding")
    parser.add_argument(
        "--config",
        default=str(_ROOT / "config" / "repos.yaml"),
        help="Path to repos.yaml (default: config/repos.yaml)",
    )
    args = parser.parse_args()

    if not Path(args.config).exists():
        print(f"[error] Config not found: {args.config}", file=sys.stderr)
        sys.exit(1)

    raw = load_config(args.config)
    routers: list[dict] = raw.get("routers", [])
    cfg_default: dict = raw.get("default", {})

    if not routers:
        print("[error] No routers found in config.", file=sys.stderr)
        sys.exit(1)

    # Filter by --repos if given
    if args.repos:
        selected = {r.lower() for r in args.repos}
        routers = [r for r in routers if r["name"].lower() in selected]
        if not routers:
            print(f"[error] No routers matched: {args.repos}", file=sys.stderr)
            sys.exit(1)

    print(f"Lucas Agent — embed-all")
    print(f"Config  : {args.config}")
    print(f"Repos   : {[r['name'] for r in routers]}")
    print(f"Force   : {args.force}")
    print(f"Dry-run : {args.dry_run}")

    total_t0 = time.perf_counter()
    errors: list[str] = []

    for router in routers:
        try:
            embed_repo(router, cfg_default, force=args.force, dry_run=args.dry_run)
        except Exception as e:
            print(f"\n  [ERROR] {router['name']}: {e}")
            errors.append(f"{router['name']}: {e}")

    total_elapsed = time.perf_counter() - total_t0
    print(f"\n{'='*64}")
    print(f"  Finished {len(routers)} repo(s) in {total_elapsed:.1f}s")
    if errors:
        print(f"  Errors ({len(errors)}):")
        for e in errors:
            print(f"    - {e}")
        sys.exit(1)
    else:
        print("  All repos embedded successfully ✓")


if __name__ == "__main__":
    main()
