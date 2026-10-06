"""Freeze ReSum training/validation IDs without using agent outcomes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"


def main() -> None:
    index = json.loads((BENCH / "task_ids.json").read_text())
    numbers = {task_id: number for number, task_id in enumerate(index, 1)}
    focused = json.loads((BENCH / "focused_tasks.json").read_text())
    excluded = {row["instance_id"] for row in focused["tasks"]}
    tasks = {row["instance_id"]: row for row in map(json.loads, (ROOT / "data/tasks.jsonl").read_text().splitlines())}
    eligible = []
    for path in sorted((BENCH / "results/calibration").glob("*/result.json")):
        record = json.loads(path.read_text())
        reference = record.get("reference_patch", {})
        if path.parent.name in excluded or not reference.get("resolved") or reference.get("excluded_tests"):
            continue
        task = tasks[path.parent.name]
        patch_lines = sum(line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
                          for line in task["patch"].splitlines())
        eligible.append({"task_number": numbers[path.parent.name], "instance_id": path.parent.name,
                         "repo": task["repo"], "reference_changed_lines": patch_lines})
    def order(row: dict) -> str:
        return hashlib.sha256(f"resum-split-v1:42:{row['instance_id']}".encode()).hexdigest()

    validation = []
    for repo, count in (("fastapi/fastapi", 7), ("Textualize/rich", 5)):
        candidates = sorted((row for row in eligible if row["repo"] == repo), key=order)
        if len(candidates) < count:
            raise RuntimeError(f"Insufficient calibrated tasks for {repo}")
        validation.extend(candidates[:count])
    val_ids = {row["instance_id"] for row in validation}
    train = sorted((row for row in eligible if row["instance_id"] not in val_ids), key=order)
    if len(train) != 64 or len(validation) != 12:
        raise RuntimeError("Calibration population changed; review the split instead of silently changing it")
    smoke = []
    for repo, count in (("fastapi/fastapi", 5), ("Textualize/rich", 3)):
        candidates = sorted((row for row in train if row["repo"] == repo and row["reference_changed_lines"] <= 200), key=order)
        if len(candidates) < count:
            raise RuntimeError(f"Insufficient bounded smoke tasks for {repo}")
        smoke.extend(candidates[:count])
    payload = {
        "version": 1, "seed": 42,
        "selection": "SHA256 ordering, stratified by repository; strict calibration only; no agent outcomes used. Smoke reference patches <=200 changed lines.",
        "caveat": "Development corpus; validation IDs are excluded from this training and tuning, but may have earlier benchmark exposure.",
        "task_index_sha256": hashlib.sha256((BENCH / "task_ids.json").read_bytes()).hexdigest(),
        "focused_manifest_sha256": hashlib.sha256((BENCH / "focused_tasks.json").read_bytes()).hexdigest(),
        "excluded_development_ids": sorted(excluded, key=numbers.get),
        "training": train, "validation": sorted(validation, key=order), "training_smoke": sorted(smoke, key=order),
    }
    destination = BENCH / "resum_task_splits.json"
    if destination.exists() and json.loads(destination.read_text()) != payload:
        raise RuntimeError("Existing frozen split differs; create a new split version after review")
    destination.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"path": str(destination), "training": len(train), "validation": len(validation), "smoke": len(smoke)}))


if __name__ == "__main__":
    main()
