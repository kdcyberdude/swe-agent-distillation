"""Read-only, descriptive analysis of the frozen 48-task QAT extension."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT = ROOT / "benchmarks/results/resum/resum-48-v1"
ARMS = ("append262k", "recent32k", "summary32k")
METRICS = ("agent_prompt_tokens", "agent_completion_tokens", "summary_input_tokens",
           "summary_output_tokens", "wall_seconds")


def read_result(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def episode(result: dict) -> dict | None:
    if result.get("status") != "complete":
        return None
    grade = (result.get("verification") or {}).get("resolved")
    if not isinstance(grade, bool):
        return None
    context = result.get("context_management") or {}
    count = context.get("summary_count")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        return None
    usage = result.get("usage") or {}
    values = (usage.get("prompt_tokens"), usage.get("completion_tokens"),
              context.get("summary_input_tokens"), context.get("summary_output_tokens"),
              result.get("elapsed_seconds"))
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0
           for value in values):
        return None
    return {"resolved": grade, "summary_count": count,
            **dict(zip(METRICS, values))}


def grade_difference(pairs: list[dict], baseline: str) -> dict:
    outcomes = Counter()
    for pair in pairs:
        summary = pair["arms"]["summary32k"]["resolved"]
        control = pair["arms"][baseline]["resolved"]
        outcomes["summary_win" if summary and not control else
                 "summary_loss" if control and not summary else "tie"] += 1
    return {name: outcomes[name] for name in ("summary_win", "summary_loss", "tie")}


def stratum(pairs: list[dict]) -> dict:
    return {"paired_triplets": len(pairs),
            "accepted_summary_compactions": sum(pair["arms"]["summary32k"]["summary_count"]
                                                for pair in pairs),
            "resolved_by_arm": {arm: sum(pair["arms"][arm]["resolved"] for pair in pairs)
                                for arm in ARMS},
            "grade_difference": {baseline: grade_difference(pairs, baseline)
                                 for baseline in ARMS[:2]},
            "descriptive_totals_by_arm": {
                arm: {metric: sum(pair["arms"][arm][metric] for pair in pairs)
                      for metric in METRICS} for arm in ARMS}}


def analyze(experiment: Path, task_index: Path) -> dict:
    manifest = json.loads((experiment / "manifest.json").read_text())
    jobs = manifest["jobs"]
    numbers = {task: number for number, task in enumerate(json.loads(task_index.read_text()), 1)}
    observed = {}
    status_counts = Counter()
    for job in jobs:
        key = (job["task"], job["seed"])
        arm = job["arm"]
        if arm not in ARMS or arm in observed.setdefault(key, {}):
            raise ValueError(f"Unexpected or duplicate arm for {key}: {arm}")
        suffix = f"/seed_{job['seed']}" if "seeds" in manifest["plan"] else ""
        result = read_result(experiment / arm / job["task"] / suffix.lstrip("/") / "result.json")
        parsed = episode(result)
        status = result.get("status", "missing")
        status_counts[status if parsed is not None else f"incomplete:{status}"] += 1
        observed[key][arm] = parsed
    pairs = []
    for (task, seed), arms in sorted(observed.items()):
        if set(arms) == set(ARMS) and all(arms.values()):
            if task not in numbers:
                raise ValueError(f"Task absent from canonical index: {task}")
            pairs.append({"task_number": numbers[task], "task_id": task,
                          "seed": seed, "arms": arms})
    compacted = [pair for pair in pairs if pair["arms"]["summary32k"]["summary_count"] > 0]
    uncompacted = [pair for pair in pairs if pair["arms"]["summary32k"]["summary_count"] == 0]
    complete = len(jobs) == 288 and status_counts["complete"] == 288 and len(pairs) == 96
    return {"experiment_id": manifest.get("experiment_id"),
            "expected_episodes": len(jobs), "complete_episodes": status_counts["complete"],
            "episode_status_counts": dict(status_counts),
            "expected_paired_triplets": len(observed), "complete_paired_triplets": len(pairs),
            "all_288_complete": complete,
            "interpretation": ("Descriptive paired counts only; full scientific review required."
                               if complete else
                               "Incomplete extension: descriptive paired counts only; no efficacy claim."),
            "compacted_summary": stratum(compacted),
            "never_compacted_summary": stratum(uncompacted),
            "paired_task_seeds": [{"task_number": pair["task_number"],
                                   "task_id": pair["task_id"], "seed": pair["seed"],
                                   "summary_compactions": pair["arms"]["summary32k"]["summary_count"]}
                                  for pair in pairs],
            "token_note": "Agent prompt/completion usage excludes separately counted summary input/output tokens; wall time is descriptive across GPU groups."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--task-index", type=Path, default=ROOT / "benchmarks/task_ids.json")
    args = parser.parse_args()
    print(json.dumps(analyze(args.experiment, args.task_index), indent=2))


if __name__ == "__main__":
    main()
