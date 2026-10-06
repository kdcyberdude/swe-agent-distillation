"""Show benchmark completion counts and a rough ETA from recent result rates."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from continue_runs import RESUME_MODELS, RESULTS


ROOT = Path(__file__).resolve().parents[1]
HARNESSES = ("mini-swe-agent", "live-swe-agent", "codex", "claude-code", "pi")
TASKS = [json.loads(line)["instance_id"] for line in (ROOT / "data/tasks.jsonl").open()]
WINDOW_SECONDS = 6 * 60 * 60


def read_result(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def eta_text(hours: float | None) -> str:
    if hours is None:
        return "not enough recent completions"
    if hours < 48:
        return f"about {hours:.1f} hours"
    return f"about {hours / 24:.1f} days"


def main() -> None:
    now = time.time()
    expected = sum(len(HARNESSES) * len(TASKS) for configs in RESUME_MODELS.values()
                   for _ in configs)
    totals = {"complete": 0, "running": 0, "incomplete": 0}
    group_counts: dict[str, dict[str, int]] = {}
    group_rates: dict[str, float] = {}

    for group, configs in RESUME_MODELS.items():
        models = [config[0] for config in configs]
        counts = {"complete": 0, "running": 0, "incomplete": 0}
        recent_completions = 0
        controller = read_result(RESULTS / f"controller_{group}.json")
        current_model = controller.get("model", "unknown")
        for model in models:
            for harness in HARNESSES:
                for task in TASKS:
                    path = RESULTS / model / harness / task / "result.json"
                    result = read_result(path)
                    status = result.get("status")
                    if status == "complete":
                        counts["complete"] += 1
                        if path.stat().st_mtime >= now - WINDOW_SECONDS:
                            recent_completions += 1
                    elif status == "running":
                        counts["running"] += 1
                    else:
                        counts["incomplete"] += 1

        counts["remaining"] = counts["running"] + counts["incomplete"]
        group_counts[group] = counts
        group_rates[group] = recent_completions / (WINDOW_SECONDS / 3600)
        for key in totals:
            totals[key] += counts[key]

    print(f"Progress at {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')}")
    print(f"Overall: {totals['complete']}/{expected} complete "
          f"({100 * totals['complete'] / expected:.1f}%), "
          f"{totals['running']} running, {totals['incomplete']} not complete")

    group_etas = []
    for group, configs in RESUME_MODELS.items():
        counts = group_counts[group]
        rate = group_rates[group]
        current = read_result(RESULTS / f"controller_{group}.json")
        current_model = current.get("model", "unknown")
        per_model = len(HARNESSES) * len(TASKS)
        current_done = 0
        current_running = 0
        if current_model in [config[0] for config in configs]:
            for harness in HARNESSES:
                for task in TASKS:
                    status = read_result(
                        RESULTS / current_model / harness / task / "result.json"
                    ).get("status")
                    if status == "complete":
                        current_done += 1
                    elif status == "running":
                        current_running += 1
        current_eta = (per_model - current_done) / rate if rate else None
        group_eta = counts["remaining"] / rate if rate else None
        if group_eta is not None:
            group_etas.append(group_eta)
        print(f"{group} GPUs: {current_model} — {current_done}/{per_model} complete; "
              f"{current_running} running; "
              f"last-6h rate {rate:.1f} completions/hour; current-model ETA {eta_text(current_eta)}; "
              f"all models in group ETA {eta_text(group_eta)}")

    if group_etas:
        print(f"Whole matrix ETA: {eta_text(max(group_etas))} if recent group rates hold "
              "and later models run at similar rates.")
    else:
        print("Whole matrix ETA: unavailable until results complete at a measurable rate.")


if __name__ == "__main__":
    main()
