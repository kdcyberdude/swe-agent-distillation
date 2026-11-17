# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub>=0.34", "duckdb>=1.3", "pyarrow==22.0.0"]
# ///
"""Screen large-teacher SWE-bench Verified task IDs against the local taxonomy.

The embedding companion supplies derived reward metadata, not the original traces.
Counts are provisional until the selected native trace files are inspected.
"""

from collections import Counter, defaultdict
import json
from pathlib import Path

import duckdb
from huggingface_hub import hf_hub_download

from analyze_mini_categories import (
    EVAL_REPOS,
    FAMILY_PATTERNS,
    STRICT_PATTERNS,
    focused_tags,
    tags,
    title_of,
)


TASK_DATASET = ("princeton-nlp/SWE-bench_Verified", "c104f840cc67f8b6eec6f759ebc8b2693d585d4a",
                "data/test-00000-of-00001.parquet")
REWARD_DATASET = ("tarsur385/swebench-verified-trajectory-embeddings-qwen3.6-27b",
                  "1aae431b8fbb510e9e29ef7ecd641df927ce2274", "data/train-00000-of-00001.parquet")
TRACE_DATASET = ("tarsur385/swebench-verified-trajectories", "773748a7c1222e8a642a7059821498e14293562a")


def download(spec):
    return hf_hub_download(spec[0], spec[2], repo_type="dataset", revision=spec[1])


def main():
    connection = duckdb.connect()
    task_rows = connection.execute(
        "select instance_id, repo, problem_statement, difficulty from read_parquet(?)", [download(TASK_DATASET)]
    ).fetchall()
    reward_rows = connection.execute(
        "select task_id, model, reward from read_parquet(?)", [download(REWARD_DATASET)]
    ).fetchall()

    tasks = {}
    for task_id, repo, statement, difficulty in task_rows:
        title = title_of(statement)
        tasks[task_id] = {
            "repo": repo,
            "difficulty": difficulty,
            "focused_tags": focused_tags(title),
            "broad_tags": sorted(set(tags(statement, STRICT_PATTERNS)) |
                                 set(tags(statement, FAMILY_PATTERNS))),
        }
    excluded_repos = {task_id for task_id, row in tasks.items()
                      if row["repo"].rsplit("/", 1)[-1].casefold() in EVAL_REPOS}
    eligible = tasks.keys() - excluded_repos
    focused = {task_id for task_id in eligible if tasks[task_id]["focused_tags"]}
    broad = {task_id for task_id in eligible if tasks[task_id]["broad_tags"]}

    models = defaultdict(Counter)
    succeeded = set()
    successful_models = defaultdict(set)
    for task_id, model, reward in reward_rows:
        assert task_id in tasks, task_id
        models[model]["rows"] += 1
        models[model]["resolved"] += reward == 1
        models[model]["focused_rows"] += task_id in focused
        models[model]["focused_resolved"] += task_id in focused and reward == 1
        models[model]["broad_rows"] += task_id in broad
        models[model]["broad_resolved"] += task_id in broad and reward == 1
        if reward == 1:
            succeeded.add(task_id)
            successful_models[task_id].add(model)

    native_resolved = 0
    for task_id in focused:
        path = f"swebench_verified_raw/gemini-3-pro/{task_id}/{task_id}.traj.json"
        local = hf_hub_download(TRACE_DATASET[0], path, repo_type="dataset", revision=TRACE_DATASET[1])
        native = json.loads(Path(local).read_text())
        assert native["instance_id"] == task_id
        assert native["info"]["docent"]["model_label"] == "gemini-3-pro"
        native_resolved += native["info"]["resolved"] is True

    report = {
        "task_dataset": {"id": TASK_DATASET[0], "revision": TASK_DATASET[1]},
        "reward_metadata_dataset": {"id": REWARD_DATASET[0], "revision": REWARD_DATASET[1]},
        "native_trace_dataset": {"id": TRACE_DATASET[0], "revision": TRACE_DATASET[1]},
        "task_count": len(tasks),
        "excluded_eval_repo_tasks": len(excluded_repos),
        "eligible_task_count": len(eligible),
        "focused_tasks": len(focused),
        "focused_with_any_success": len(focused & succeeded),
        "focused_native_gemini_pro_resolved": native_resolved,
        "broad_tasks": len(broad),
        "broad_with_any_success": len(broad & succeeded),
        "focused_family_counts": dict(Counter(tag for task_id in focused
                                              for tag in tasks[task_id]["focused_tags"])),
        "models": {model: dict(counts) for model, counts in sorted(models.items())},
        "caveat": "The 13 focused Gemini Pro successes were checked in native trace files; broader and model-level rewards come from a derived companion with 4,989 of 5,000 rows.",
    }
    output = Path("data/sft_seed/frontier_verified_report.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    with Path("data/sft_seed/frontier_verified_task_ids.jsonl").open("w") as stream:
        for task_id in sorted(eligible):
            stream.write(json.dumps({
                "instance_id": task_id,
                "repo": tasks[task_id]["repo"],
                "difficulty": tasks[task_id]["difficulty"],
                "focused_tags": tasks[task_id]["focused_tags"],
                "broad_tags": tasks[task_id]["broad_tags"],
                "successful_models": sorted(successful_models[task_id]),
            }, separators=(",", ":")) + "\n")
    print(json.dumps({key: report[key] for key in (
        "task_count", "excluded_eval_repo_tasks", "eligible_task_count", "focused_tasks",
        "focused_with_any_success", "focused_native_gemini_pro_resolved",
        "broad_tasks", "broad_with_any_success"
    )}, indent=2))


if __name__ == "__main__":
    main()
