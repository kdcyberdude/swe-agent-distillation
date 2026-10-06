"""CPU-only gate for a frozen BF16 prepared_rollouts.json.

Reports complete four-rollout groups. An optional selection copies the original
JSON object text for one eligible group into a new file without changing the
source or any rollout/provenance field.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resum_training import load_rollouts, rollout_advantages


ROOT = Path(__file__).resolve().parents[2]
TASK_IDS = ROOT / "benchmarks/task_ids.json"


def original_objects(source: Path) -> list[tuple[dict, str]]:
    """Keep each record's exact JSON text when making a selected subset."""
    data = source.read_bytes().decode("utf-8")
    decoder = json.JSONDecoder()
    pos = 0

    def skip_space(index: int) -> int:
        while index < len(data) and data[index].isspace():
            index += 1
        return index

    pos = skip_space(pos)
    if data[pos:pos + 1] != "[":
        raise ValueError("Input must be a JSON array")
    pos += 1
    objects = []
    while True:
        pos = skip_space(pos)
        if data[pos:pos + 1] == "]":
            if data[skip_space(pos + 1):]:
                raise ValueError("Trailing data after rollout array")
            return objects
        start = pos
        record, pos = decoder.raw_decode(data, pos)
        objects.append((record, data[start:pos]))
        pos = skip_space(pos)
        if data[pos:pos + 1] == ",":
            pos += 1
        elif data[pos:pos + 1] != "]":
            raise ValueError("Expected comma or closing bracket")


def report(source: Path, task_index: Path) -> tuple[dict, list]:
    rollouts = load_rollouts(source, expected_group_size=4)
    advantages = rollout_advantages(rollouts)
    ids = json.loads(task_index.read_text())
    numbers = {task_id: number for number, task_id in enumerate(ids, 1)}
    groups = defaultdict(list)
    for rollout in rollouts:
        if rollout.task_id not in numbers:
            raise ValueError(f"Task absent from canonical index: {rollout.task_id}")
        groups[rollout.task_id].append(rollout)

    rows = []
    for task_id, group in sorted(groups.items(), key=lambda item: numbers[item[0]]):
        grades = [rollout.reward for rollout in group]
        compactions = sum(max(segment.resum_segment_index for segment in rollout.segments)
                          for rollout in group)
        mixed = any(advantages[(task_id, rollout.rollout_id)] != 0 for rollout in group)
        rows.append({
            "task_number": numbers[task_id], "task_id": task_id,
            "rollout_ids": [rollout.rollout_id for rollout in group],
            "grades": grades, "mixed_rewards": mixed,
            "compactions": compactions,
            "calls": sum(len(rollout.segments) for rollout in group),
            "action_tokens": sum(rollout.action_count for rollout in group),
            "sequences": sum(len(rollout.segments) for rollout in group),
            "sequence_tokens": sum(len(segment.input_ids) for rollout in group
                                   for segment in rollout.segments),
            "eligible_one_task_diagnostic": mixed and compactions > 0,
        })
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    return {"source": str(source.resolve()), "source_sha256": digest,
            "policy_version": rollouts[0].policy_version,
            "policy_checkpoint": rollouts[0].policy_checkpoint,
            "base_checkpoint_sha256": rollouts[0].base_checkpoint_sha256,
            "groups": rows,
            "eligible_task_ids": [row["task_id"] for row in rows
                                  if row["eligible_one_task_diagnostic"]]}, rollouts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("--task-index", type=Path, default=TASK_IDS)
    parser.add_argument("--select-task", help="eligible task ID to write as four original JSON objects")
    parser.add_argument("--output", type=Path, help="new path for selected four-rollout JSON")
    args = parser.parse_args()
    if bool(args.select_task) != bool(args.output):
        parser.error("--select-task and --output must be supplied together")
    result, rollouts = report(args.rollouts, args.task_index)
    if args.select_task:
        if args.select_task not in result["eligible_task_ids"]:
            parser.error("selected task is not eligible for the one-task diagnostic")
        if args.output.resolve() == args.rollouts.resolve():
            parser.error("output must differ from source")
        originals = original_objects(args.rollouts)
        if [(record["task_id"], record["rollout_id"]) for record, _ in originals] != [
                (rollout.task_id, rollout.rollout_id) for rollout in rollouts]:
            raise ValueError("Source changed while preparing selection")
        selected = [raw for record, raw in originals if record["task_id"] == args.select_task]
        with args.output.open("xb") as output:
            output.write(("[\n" + ",\n".join(selected) + "\n]\n").encode("utf-8"))
        load_rollouts(args.output, expected_group_size=4,
                      expected_policy_version=result["policy_version"])
        result["selected_output"] = str(args.output.resolve())
        result["selected_output_sha256"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
    if hashlib.sha256(args.rollouts.read_bytes()).hexdigest() != result["source_sha256"]:
        raise ValueError("Source changed during inspection")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
