"""Small, atomic records for the isolated ReSum experiment."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as output:
            json.dump(value, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def episode_summary(result: dict, directory: Path | None = None, context: int | None = None) -> dict:
    usage = result.get("usage") or result.get("model_call_telemetry") or {}
    if not isinstance(usage, dict):
        usage = {}
    context_stats = result.get("context_management") or {}
    requests = []
    if directory is not None:
        try:
            with (directory / "context_requests.jsonl").open() as stream:
                for line in stream:
                    request = json.loads(line)
                    requests.append({"kind": request.get("kind"),
                                     "input_tokens": request.get("input_tokens"),
                                     "max_tokens": request.get("max_tokens")})
        except (OSError, json.JSONDecodeError):
            pass
    reserved = [request["input_tokens"] + request["max_tokens"] for request in requests
                if isinstance(request["input_tokens"], int) and
                isinstance(request["max_tokens"], int)]
    return {
        "status": result.get("status"),
        "resolved": (result.get("verification") or {}).get("resolved"),
        "elapsed_seconds": result.get("elapsed_seconds"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "peak_prompt_tokens": usage.get("peak_prompt_tokens"),
        "summary_count": context_stats.get("summary_count"),
        "summary_seconds": context_stats.get("summary_seconds"),
        "summary_input_tokens": context_stats.get("summary_input_tokens"),
        "summary_output_tokens": context_stats.get("summary_output_tokens"),
        "context_errors": context_stats.get("context_errors", []),
        "model_calls": result.get("model_calls"),
        "checked_context_requests": len(reserved),
        "max_reserved_context_tokens": max(reserved, default=None),
        "context_violation": any(value > context for value in reserved) if context else None,
        "error_type": result.get("error_type"),
        "error": result.get("error"),
    }
