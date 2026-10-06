"""Read-only scientific/source admission check for the interrupted extension."""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "grpo_workstation_lab/experiments/RESUM48CONTINUATIONAUDIT1.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect():
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import resum_experiments as experiment
    import resum_48_paired_analysis as analysis

    plan = experiment.assessed_extension_plan(experiment.load_plan())
    directory = experiment.experiment_dir(plan)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    source_checks = {name: {"frozen_sha256": frozen, "current_sha256": sha(ROOT / name)}
                     for name, frozen in manifest["code_sha256"].items()}
    changed = {name: check for name, check in source_checks.items()
               if check["current_sha256"] != check["frozen_sha256"]}
    try:
        experiment.ensure_manifest(plan, write=False)
        source_manifest_error = None
    except RuntimeError as error:
        source_manifest_error = str(error)
    index = json.loads((ROOT / "benchmarks/task_ids.json").read_text())
    states = defaultdict(dict)
    status_counts = Counter()
    open_jobs = []
    for job in manifest["jobs"]:
        path = directory / job["id"] / "result.json"
        result = analysis.read_result(path)
        complete = analysis.episode(result) is not None
        status = "complete" if complete else result.get("status", "missing")
        status_counts[(job["group"], status)] += 1
        states[(job["task"], job["seed"])][job["arm"]] = complete
        if not complete:
            open_jobs.append({**job, "canonical_task_number": index.index(job["task"]) + 1,
                              "observed_status": status, "original_result_path": str(path.relative_to(ROOT))})
    for job in open_jobs:
        job["completed_companion_arms"] = [arm for arm, complete in states[(job["task"], job["seed"])].items() if complete]
    paths = subprocess.run([
        "rg", "--files", "--hidden", "--no-ignore", "benchmarks", "grpo_workstation_lab", "openscience_workstation_lab",
        "-g", "run_one.py", "-g", "resum_context.py", "-g", "serve_model.py", "-g", "*.orig", "-g", "*.bak",
        "-g", "!**/.venv/**", "-g", "!**/agent-env/**", "-g", "!**/training-env/**",
        "-g", "!**/vendor/**", "-g", "!**/workspace/**"], cwd=ROOT,
        capture_output=True, text=True, check=True).stdout.splitlines()
    matches = {name: [] for name in changed}
    for name in paths:
        path = ROOT / name
        if path.stat().st_size <= 1024 * 1024:
            digest = sha(path)
            for source, check in changed.items():
                if digest == check["frozen_sha256"]:
                    matches[source].append(name)
    units = ["gemma-swe-resum-extension@4090.service", "gemma-swe-resum-extension@5090.service",
             "gemma-swe-resum-base-rollouts.service", "gemma-swe-resum.service"]
    observed = subprocess.run(["systemctl", "--user", "show", *units,
                               "-p", "Id", "-p", "ActiveState", "-p", "MainPID"],
                              capture_output=True, text=True, check=True).stdout
    return {"schema_version": 1, "observed_utc": datetime.now(timezone.utc).isoformat(),
            "collector_sha256": sha(Path(__file__).resolve()), "original_manifest_sha256": sha(manifest_path),
            "scientific_assessment_gate_valid_now": True, "scientific_gate_sha256": plan["assessment_gate_sha256"],
            "current_plan_matches_original": plan == manifest["plan"], "source_checks": source_checks,
            "readonly_original_manifest_check_error": source_manifest_error,
            "launch_admitted": False, "named_backup_search_files_checked": len(paths),
            "named_backup_exact_frozen_source_matches": matches,
            "observed_original_units": observed,
            "planned_gpu_group_status_counts": {f"{group}:{status}": count for (group, status), count in status_counts.items()},
            "open_job_count": len(open_jobs), "open_jobs": open_jobs,
            "one_missing_arm_can_complete_triplet": [job["id"] for job in open_jobs if len(job["completed_companion_arms"]) == 2],
            "interpretation": "The old scientific approval still binds its evidence and logical plan. It does not erase current executable-source drift. Named backups in the three workspace directories contain no exact changed-source copies; this is a scoped search, not proof that no copy exists elsewhere.",
            "next_gate": "Freeze and independently review a new source/result contract before any continuation. Preserve old partial and stale artifacts; report source/protocol differences and compare only matched protocol versions. New global source bytes cannot be labeled an unchanged old run."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = collect()
    if args.write:
        with OUTPUT.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    print(json.dumps({"artifact": str(OUTPUT) if args.write else None, "sha256": sha(OUTPUT) if args.write else None,
                      "manifest_error": report["readonly_original_manifest_check_error"],
                      "open_jobs": report["open_job_count"],
                      "single_missing_arm_triplets": len(report["one_missing_arm_can_complete_triplet"]),
                      "group_statuses": report["planned_gpu_group_status_counts"]}))
