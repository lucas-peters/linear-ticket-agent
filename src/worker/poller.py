"""Polling loop + CLI for the DCI pipeline."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Load yaml (fallback to manual if not installed)
try:
    import yaml
except ImportError:
    yaml = None

from worker.pipeline import PipelineConfig, TicketPipeline  # noqa: E402

STATE_FILE = "/opt/lucas-agent/data/state.json"


def load_state() -> dict:
    p = Path(STATE_FILE)
    if p.exists():
        return json.loads(p.read_text())
    return {"last_checked": None, "processed": []}


def save_state(state: dict) -> None:
    Path(STATE_FILE).parent.mkdir(parents=True, exist_ok=True)
    Path(STATE_FILE).write_text(json.dumps(state, indent=2, default=str))


def process_once(config: PipelineConfig, post_comments: bool = True, issue_key: str | None = None) -> None:
    """Single poll cycle."""
    pipeline = TicketPipeline(config)
    state = load_state()
    processed = set(state.get("processed", []))

    if issue_key:
        # Process a specific ticket
        if issue_key in processed:
            print(f"[poller] {issue_key} already processed")
            return
        try:
            pipeline.process_ticket(issue_key, post_comment=post_comments)
            processed.add(issue_key)
            state["processed"] = list(processed)
            save_state(state)
        except Exception as e:
            print(f"[poller] Error: {e}")
        return

    # Poll for new
    from linear import LinearClient
    lc = LinearClient()
    state_name = "Unstarted"
    team = config.linear_team_key

    issues = lc.list_new_issues(team_key=team, state=state_name)
    print(f"[poller] Found {len(issues)} new {state_name} issues in {team}")

    for issue in issues:
        key = issue["identifier"]
        if key in processed:
            continue
        try:
            pipeline.process_ticket(key, post_comment=post_comments)
            processed.add(key)
        except Exception as e:
            print(f"[poller] Error processing {key}: {e}")

    state["last_checked"] = datetime.now(timezone.utc).isoformat()
    state["processed"] = list(processed)[-500:]
    save_state(state)


def main():
    parser = argparse.ArgumentParser(description="Lucas Agent — DCI pipeline for Linear tickets")
    parser.add_argument("--ticket", help="Process a specific ticket key")
    parser.add_argument("--no-post", action="store_true", help="Don't post comments to Linear")
    parser.add_argument("--poll", action="store_true", help="Continuous polling loop")
    parser.add_argument("--interval", type=int, default=300, help="Poll interval (seconds)")
    parser.add_argument("--config", default="/opt/lucas-agent/config/repos.yaml")
    args = parser.parse_args()

    config = PipelineConfig.load(args.config)

    if args.ticket:
        process_once(config, post_comments=not args.no_post, issue_key=args.ticket.upper())
        return

    if args.poll:
        print(f"[poller] Starting loop (interval={args.interval}s)")
        running = True
        def handle_signal(sig, frame):
            nonlocal running
            running = False
        signal.signal(signal.SIGINT, handle_signal)
        signal.signal(signal.SIGTERM, handle_signal)

        while running:
            try:
                process_once(config, post_comments=not args.no_post)
            except Exception as e:
                print(f"[poller] Cycle error: {e}")
            for _ in range(args.interval):
                if not running:
                    break
                time.sleep(1)
        return

    # Default: single poll
    process_once(config, post_comments=not args.no_post)


if __name__ == "__main__":
    main()
