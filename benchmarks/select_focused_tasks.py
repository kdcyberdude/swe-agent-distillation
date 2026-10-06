"""Extend the frozen, diverse, grader-calibrated comparison set."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from run_one import GRADER_VERSION, ROOT, grader_image_id


ADDITIONAL_QUOTAS = {"fastapi/fastapi": 10, "Textualize/rich": 9,
                     "psf/requests": 5}
MAX_CHANGED_LINES = 600
OUTPUT = ROOT / "benchmarks/focused_tasks.json"


def changed_lines(patch: str) -> int:
    return sum(line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
               for line in patch.splitlines())


def words(task: dict) -> set[str]:
    files = " ".join(re.findall(r"^\+\+\+ b/(.*)$", task["patch"], re.M))
    return set(re.findall(r"[a-z][a-z0-9_]{2,}", (task["problem_statement"] + " " + files).lower()))


def similarity(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def choose(candidates: list[dict], selected: list[dict]) -> dict:
    vocabulary = [words(task) for task in selected]
    return min(candidates, key=lambda task: (
        max((similarity(words(task), prior) for prior in vocabulary), default=0.0),
        hashlib.sha256(("focused-v1:" + task["instance_id"]).encode()).hexdigest(),
    ))


def main() -> None:
    if not OUTPUT.exists():
        raise SystemExit(f"Expected the completed 24-task selection at {OUTPUT}")
    manifest = json.loads(OUTPUT.read_text())
    prior_tasks = manifest.get("tasks", [])
    if len(prior_tasks) != 24 or len({task["instance_id"] for task in prior_tasks}) != 24:
        raise SystemExit(f"Expected 24 unique frozen tasks in {OUTPUT}; found {len(prior_tasks)}")
    image_id = grader_image_id()
    if (manifest.get("grader_version") != GRADER_VERSION
            or manifest.get("grader_image_id") != image_id):
        raise RuntimeError("The current grader differs from the one used for the frozen 24-task set")
    all_tasks = [json.loads(line) for line in (ROOT / "data/tasks.jsonl").open()]
    by_id = {task["instance_id"]: task for task in all_tasks}
    selected_ids = {task["instance_id"] for task in prior_tasks}
    if not selected_ids <= by_id.keys():
        raise RuntimeError("The frozen task manifest includes IDs missing from data/tasks.jsonl")
    selected = [by_id[task["instance_id"]] for task in prior_tasks]
    new_tasks: list[dict] = []
    tiers: dict[str, str] = {}
    for repo, quota in ADDITIONAL_QUOTAS.items():
        eligible = []
        for task in all_tasks:
            if (task["repo"] != repo or task["instance_id"] in selected_ids
                    or changed_lines(task["patch"]) > MAX_CHANGED_LINES):
                continue
            path = ROOT / "benchmarks/results/calibration" / task["instance_id"] / "result.json"
            try:
                calibration = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            reference = calibration.get("reference_patch", {})
            if (calibration.get("grader_version") == GRADER_VERSION
                    and calibration.get("grader_image_id") == image_id
                    and reference.get("resolved") is True
                    and not reference.get("excluded_tests")):
                eligible.append(task)
        eligible.sort(key=lambda task: (changed_lines(task["patch"]), task["instance_id"]))
        if len(eligible) < quota:
            raise RuntimeError(f"{repo}: only {len(eligible)} unused strict calibrated tasks for quota {quota}")
        buckets = [eligible[i * len(eligible) // 3:(i + 1) * len(eligible) // 3]
                   for i in range(3)] if len(eligible) > 1 else [eligible]
        for turn in range(quota):
            tier = turn % len(buckets)
            candidates = [task for task in buckets[tier]
                          if task["instance_id"] not in selected_ids]
            if not candidates:
                candidates = [task for task in eligible
                              if task["instance_id"] not in selected_ids]
            task = choose(candidates, selected)
            selected.append(task)
            selected_ids.add(task["instance_id"])
            new_tasks.append(task)
            tiers[task["instance_id"]] = ("small", "medium", "large")[tier] if len(buckets) == 3 else "only"
    manifest = {
        "selection_version": 2,
        "method": "The original 24-task selection is preserved. Add 10 FastAPI, 9 Rich, and 5 Requests tasks from unused strictly calibrated tasks (no unused eligible HTTPX task remains); span patch-size tertiles and greedily favor new issue text and changed paths. Agent outcomes were not used.",
        "grader_version": GRADER_VERSION,
        "grader_image_id": image_id,
        "tasks": [*prior_tasks,
                  *[{"instance_id": task["instance_id"], "repo": task["repo"],
                     "title": task["problem_statement"].splitlines()[0][:160],
                     "changed_lines_in_reference": changed_lines(task["patch"]),
                     "size_tier": tiers[task["instance_id"]]}
                    for task in new_tasks]],
    }
    OUTPUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Extended selection to {len(manifest['tasks'])} tasks in {OUTPUT}")
    for task in manifest["tasks"][len(prior_tasks):]:
        print(f"{task['instance_id']:18} {task['size_tier']:6} {task['changed_lines_in_reference']:4} {task['title']}")


if __name__ == "__main__":
    main()
