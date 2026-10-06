"""Describe available two-arm pairs without completing or changing the old run."""

import argparse
import hashlib
import itertools
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "grpo_workstation_lab/experiments/RESUM48READONLYAUDIT1.json"
OUTPUT = ROOT / "grpo_workstation_lab/experiments/RESUM48PARTIALPAIRAUDIT1.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect():
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import resum_48_paired_analysis as existing

    prior = json.loads(AUDIT.read_text())
    for name, expected in prior["source_sha256"].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError(f"Prior audit source drifted: {name}")
    for name, record in prior["present_episode_artifacts"].items():
        if sha(ROOT / name) != record["sha256"]:
            raise RuntimeError(f"Prior audit result drifted: {name}")
    directory = existing.DEFAULT_EXPERIMENT
    manifest = json.loads((directory / "manifest.json").read_text())
    index = json.loads((ROOT / "benchmarks/task_ids.json").read_text())
    grouped = defaultdict(dict)
    group_counts = Counter()
    for job in manifest["jobs"]:
        path = directory / job["id"] / "result.json"
        result = existing.read_result(path)
        parsed = existing.episode(result)
        if parsed:
            if str(path.relative_to(ROOT)) not in prior["present_episode_artifacts"]:
                raise RuntimeError("New terminal result appeared; make a fresh prior audit")
            key = (job["task"], job["seed"])
            if job["arm"] in grouped[key]:
                raise RuntimeError("Duplicate task/seed/arm")
            grouped[key][job["arm"]] = {"gpu_group": job["group"], **parsed}
            group_counts[job["group"]] += 1
    comparisons = []
    for left, right in itertools.combinations(existing.ARMS, 2):
        pairs = [{"task_number": index.index(task) + 1, "task_id": task, "seed": seed,
                  "arms": {left: arms[left], right: arms[right]}}
                 for (task, seed), arms in grouped.items() if left in arms and right in arms]
        counts = Counter("left_win" if p["arms"][left]["resolved"] and not p["arms"][right]["resolved"] else
                         "right_win" if p["arms"][right]["resolved"] and not p["arms"][left]["resolved"] else "tie"
                         for p in pairs)
        comparisons.append({"left_arm": left, "right_arm": right, "available_pairs": len(pairs),
                            "grade_counts": dict(counts), "pairs": pairs,
                            "descriptive_cost_totals": {
                                arm: {metric: sum(pair["arms"][arm][metric] for pair in pairs)
                                      for metric in existing.METRICS} for arm in (left, right)},
                            "summary_compacted_pairs": sum(pair["arms"].get("summary32k", {}).get("summary_count", 0) > 0 for pair in pairs),
                            "accepted_summary_compactions": sum(pair["arms"].get("summary32k", {}).get("summary_count", 0) for pair in pairs)})
    return {"schema_version": 1, "observed_utc": datetime.now(timezone.utc).isoformat(),
            "prior_audit_path": str(AUDIT.relative_to(ROOT)), "prior_audit_sha256": sha(AUDIT),
            "collector_sha256": sha(Path(__file__).resolve()),
            "complete_episodes_by_planned_gpu_group": dict(group_counts), "comparisons": comparisons,
            "complete_three_arm_triplets": prior["complete_paired_triplets"],
            "interpretation": "Available-case descriptive pairs from an interrupted queue; incomplete selection and trajectory/scheduling differences prevent an efficacy or throughput claim. Zero complete 5090-assigned results are not a serving infeasibility finding.",
            "required_followup": "Finish the fixed task/seed/arm protocol under reviewed provenance and resources; preserve old partial/stale artifacts and report any new attempt controls separately."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = collect()
    if args.write:
        with OUTPUT.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    print(json.dumps({"artifact": str(OUTPUT) if args.write else None,
                      "sha256": sha(OUTPUT) if args.write else None,
                      "complete_by_gpu_group": report["complete_episodes_by_planned_gpu_group"],
                      "comparisons": [{key: row[key] for key in ("left_arm", "right_arm", "available_pairs", "grade_counts", "summary_compacted_pairs", "accepted_summary_compactions")} for row in report["comparisons"]]}))
