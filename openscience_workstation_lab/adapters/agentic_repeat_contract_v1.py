"""Freeze 20 temperature-1 seed slots for each saved Agentic baseline failure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import agentic_fp8_screen_channel_v2 as screen

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "openscience_workstation_lab/configs/agentic_repeat_contract_v1.json"
SEED_START = 2026093000


def contract():
    cohort = screen.cohort()
    baseline = cohort["agentic_baseline_48"]
    failures = [row for row in baseline if row["resolved"] is False]
    if (len(baseline) != 48 or len(failures) != 12 or
            [row["instance_id"] for row in failures] != cohort["agentic_failed_ids"]):
        raise RuntimeError("Frozen baseline/failure cohort differs")
    task_index = json.loads((ROOT / "benchmarks/task_ids.json").read_text())
    generation = ROOT / "models/agentic-27b/generation_config.json"
    defaults = json.loads(generation.read_text())
    if {key: defaults.get(key) for key in ("temperature", "top_p", "top_k")} != {
            "temperature": 1.0, "top_p": 0.95, "top_k": 20}:
        raise RuntimeError("Local model sampling defaults changed")
    tasks = []
    for position, row in enumerate(failures):
        saved_path = ROOT / row["result_path"]
        if screen.sha(saved_path) != row["result_sha256"]:
            raise RuntimeError("Saved failure bytes changed")
        result = json.loads(saved_path.read_text())
        task = row["instance_id"]
        if (result.get("status") != "complete" or result.get("instance_id") != task or
                result.get("model_revision") != screen.MODEL_REVISION or
                result.get("harness") != "mini-swe-agent" or
                result.get("verification", {}).get("resolved") is not False or
                result.get("grader_version") != screen.GRADER_VERSION or
                result.get("grader_image_id") != screen.GRADER_IMAGE or
                task_index.count(task) != 1):
            raise RuntimeError("Saved failure identity or verifier differs")
        snapshot = ROOT / f"data/snapshots/{task}.tgz"
        tasks.append({"task_number": task_index.index(task) + 1, "instance_id": task,
            "baseline_result_path": row["result_path"],
            "baseline_result_sha256": row["result_sha256"],
            "task_snapshot_sha256": screen.sha(snapshot),
            "attempts": [{"attempt_number": attempt + 1,
                "seed": SEED_START + position * 20 + attempt,
                "run_id": f"AGENTICFP8REPEATV1F{position + 1:02d}A{attempt + 1:02d}"}
                for attempt in range(20)]})
    seeds = [a["seed"] for task in tasks for a in task["attempts"]]
    if len(seeds) != len(set(seeds)) or len(seeds) != 240:
        raise RuntimeError("240 distinct predeclared seeds required")
    return {"schema_version": 1, "status": "prospective_seed_contract_no_jobs_authorized",
        "cohort_sha256": screen.COHORT_SHA256, "model_revision": screen.MODEL_REVISION,
        "selected_fp8_representation": None,
        "representation_selection_gate": "Freeze a qualified FP8 serving representation after the first24 screen and its review; bind it identically across all 240 attempts before execution.",
        "harness": "mini-swe-agent", "context_window": 262144,
        "max_output_tokens_per_call": 65536, "max_steps": None,
        "temperature": 1.0, "top_p": 0.95, "top_k": 20,
        "generation_config_sha256": screen.sha(generation),
        "sampler_gate": "Require forwarded temperature=1, top_p=0.95 and the attempt seed; attest effective top_k=20 from the pinned model defaults.",
        "episode_deadline_seconds": 14400, "unit_deadline_seconds": 15000,
        "stop_deadline_seconds": 90, "docker_slots_per_attempt": 1,
        "grader_version": screen.GRADER_VERSION, "grader_image_id": screen.GRADER_IMAGE,
        "fresh_reset_each_attempt": True, "retry_in_place": False,
        "outcome_accounting": "Retain all 240 slots, failures, timeouts and infrastructure errors. Never replace a failed attempt or condition denominators on success. Report infrastructure errors separately and bound missing outcomes.",
        "requested_pass_at_k": [1, 6, 20], "tasks": tasks,
        "adapter_sha256": screen.sha(Path(__file__))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = contract()
    if args.write:
        with OUTPUT.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    elif OUTPUT.exists() and json.loads(OUTPUT.read_text()) != result:
        raise RuntimeError("Frozen repeat seed contract changed")
    print(json.dumps({"output": str(OUTPUT), "failed_tasks": len(result["tasks"]),
        "attempt_slots": 240, "seed_first": SEED_START, "seed_last": SEED_START + 239,
        "selected_fp8_representation": None, "jobs_launched": 0}, indent=2))
