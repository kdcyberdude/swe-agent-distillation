"""Refresh cached usage summaries from immutable agent traces after runner updates."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from run_one import ROOT, summarize_cli_usage, summarize_telemetry, summarize_usage


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="Restrict the refresh to one model")
    args = parser.parse_args()
    root = ROOT / "benchmarks/results"
    models = [root / args.model] if args.model else [path for path in root.iterdir() if path.is_dir()]
    changes = []
    for model in models:
        for harness in ("mini-swe-agent", "live-swe-agent", "codex", "claude-code", "pi"):
            for path in (model / harness).glob("*/result.json"):
                try:
                    record = json.loads(path.read_text())
                except json.JSONDecodeError:
                    continue
                if record.get("status") != "complete":
                    continue
                usage = record.get("usage") or {}
                if harness in ("mini-swe-agent", "live-swe-agent"):
                    source = path.parent / "trajectory.json"
                    refreshed = summarize_usage(source)
                elif harness in ("codex", "claude-code") and usage.get("usage_source", "").startswith("local_"):
                    source = path.parent / "llm_requests.jsonl"
                    refreshed = summarize_telemetry(source)
                else:
                    source = path.parent / "events.jsonl"
                    refreshed = summarize_cli_usage(source, harness)
                if not source.exists() or not refreshed:
                    continue
                for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "peak_prompt_tokens"):
                    if usage.get(key) != refreshed.get(key):
                        raise RuntimeError(f"Usage total changed for {path}: {key}")
                if usage != refreshed:
                    changes.append((path, record, refreshed, source))
    for path, record, refreshed, source in changes:
        archive = path.parent / "metadata_correction" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        archive.mkdir(parents=True)
        shutil.copy2(path, archive / "result.json")
        record["usage"] = refreshed
        record.setdefault("metadata_corrections", []).append({
            "at": datetime.now(timezone.utc).isoformat(),
            "reason": "Refresh usage fields from saved raw trace without changing token totals",
            "previous_result_path": str(archive / "result.json"),
            "source": source.name,
        })
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        os.replace(temporary, path)
    print(f"Refreshed {len(changes)} cached results")


if __name__ == "__main__":
    main()
