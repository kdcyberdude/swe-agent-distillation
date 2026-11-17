"""Combine pinned candidate manifests by distinct task ID, not trace row."""

from collections import Counter, defaultdict
import json
from pathlib import Path


ROOT = Path("data/sft_seed")
SOURCES = {
    "mini_27b_30b": "mini_category_tasks.jsonl",
    "claude_gpt_swe_smith": "swe_smith_frontier_task_ids.jsonl",
    "verified_ten_models": "frontier_verified_task_ids.jsonl",
    "qwen35_122b": "open_swe_qwen35_122b_task_ids.jsonl",
    "minimax_m25": "open_swe_minimax_m25_task_ids.jsonl",
}


def load_source(name, path):
    tasks = {}
    for line in path.open():
        row = json.loads(line)
        if name == "verified_ten_models" and not row["successful_models"]:
            continue
        narrow = row.get("strict_tags", row.get("focused_tags", []))
        if narrow:
            tasks[row["instance_id"].casefold()] = set(narrow)
    return tasks


def summary(source_tasks, selected_sources):
    labels = defaultdict(set)
    for name in selected_sources:
        for task_id, tags in source_tasks[name].items():
            labels[task_id].update(tags)
    return {"unique_tasks": len(labels),
            "family_counts": dict(sorted(Counter(tag for tags in labels.values() for tag in tags).items()))}


def main():
    # Preserve source provenance for the active-parameter interpretation of the
    # 30B-A3B teacher: only the NVIDIA records survive that stricter gate.
    mini_all = {}
    mini_nvidia = {}
    for line in (ROOT / SOURCES["mini_27b_30b"]).open():
        row = json.loads(line)
        if row["strict_tags"]:
            key = row["instance_id"].casefold()
            mini_all[key] = set(row["strict_tags"])
            if row["source"] == "nvidia":
                mini_nvidia[key] = set(row["strict_tags"])

    source_tasks = {"mini_27b_30b": mini_all}
    for name, filename in SOURCES.items():
        if name != "mini_27b_30b":
            source_tasks[name] = load_source(name, ROOT / filename)

    seen = set()
    per_source = {}
    for name, tasks in source_tasks.items():
        per_source[name] = {"focused_success_tasks": len(tasks), "new_distinct_tasks": len(tasks.keys() - seen)}
        seen.update(tasks)

    all_sources = list(source_tasks)
    frontier_sources = all_sources[1:]
    active_source_tasks = dict(source_tasks)
    active_source_tasks["mini_27b_30b"] = mini_nvidia
    report = {
        "model_size_policy": "Known teachers below 5B total excluded. Proprietary sizes undisclosed and tracked separately.",
        "per_source": per_source,
        "total_parameter_gate_with_named_proprietary_teachers": summary(source_tasks, all_sources),
        "active_parameter_gate_with_named_proprietary_teachers": summary(active_source_tasks, all_sources),
        "known_active_at_least_5b_only": summary(active_source_tasks,
                                                  ["mini_27b_30b", "qwen35_122b", "minimax_m25"]),
        "larger_teacher_coverage": summary(source_tasks, frontier_sources),
        "caveat": "Source task identity/category screen only; no conversation quality, provider rights, or target-harness conversion has been audited.",
    }
    output = ROOT / "large_teacher_screen.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
