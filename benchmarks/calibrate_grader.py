"""Check the local test setup against each task's reference patch."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from run_one import GRADER_VERSION, ROOT, grader_image_id, load_task, verify


def calibrate(instance_id: str, *, baseline: bool) -> dict:
    task = load_task(instance_id)
    output_dir = ROOT / "benchmarks/results/calibration" / instance_id
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "result.json"
    image_id = grader_image_id()
    if output_path.exists():
        cached = json.loads(output_path.read_text())
        if (cached.get("status") == "complete"
                and cached.get("grader_version") == GRADER_VERSION
                and cached.get("grader_image_id") == image_id):
            return cached
    record = {"instance_id": instance_id, "started_at": datetime.now(timezone.utc).isoformat(),
              "grader_version": GRADER_VERSION, "grader_image_id": image_id}
    try:
        record["reference_patch"] = verify(task, task["patch"], output_dir / "gold")
        if baseline:
            record["unmodified_baseline"] = verify(task, "", output_dir / "baseline")
        record["status"] = "complete"
    except Exception as exc:
        record.update(status="error", error_type=type(exc).__name__, error=str(exc))
    output_path.write_text(json.dumps(record, indent=2))
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance")
    parser.add_argument("--instances", nargs="+")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    if args.all:
        instances = [json.loads(line)["instance_id"] for line in (ROOT / "data/tasks.jsonl").open()]
    elif args.instances:
        instances = args.instances
    elif args.instance:
        instances = [args.instance]
    else:
        parser.error("Use --instance, --instances, or --all")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(calibrate, instance, baseline=args.baseline): instance for instance in instances}
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)


if __name__ == "__main__":
    main()
