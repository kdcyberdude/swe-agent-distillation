# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub>=0.34", "duckdb>=1.3", "pyarrow==22.0.0"]
# ///
"""Count Claude/GPT SWE-smith successes by the local repair-skill taxonomy.

Reads the publisher's `tool` representation once; alternate representations of
the same sessions are not additional source tasks.
"""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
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


TRACES = ("SWE-bench/SWE-smith-trajectories", "08e109b4a59eaeebf80e4675cd125d42e7ac99a4")
TASKS = ("SWE-bench/SWE-smith-py", "77cab9055d42ab4a5c25c89a8f937096db13558e")


def download(spec):
    repo, revision, path = spec
    return hf_hub_download(repo, path, repo_type="dataset", revision=revision)


def main():
    trace_jobs = [(*TRACES, f"data/tool-{i:05d}-of-00008.parquet") for i in range(8)]
    task_jobs = [(*TASKS, f"data/train-{i:05d}-of-00011.parquet") for i in range(11)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        trace_files = list(executor.map(download, trace_jobs))
        task_files = list(executor.map(download, task_jobs))

    connection = duckdb.connect()
    task_metadata = {}
    for path in task_files:
        for task_id, repo, issue in connection.execute(
            "select instance_id, repo, problem_statement from read_parquet(?)", [path]
        ).fetchall():
            task_metadata[task_id.casefold()] = (repo, issue or "")

    attempts = Counter()
    successes = Counter()
    model_rows = Counter()
    model_resolved = Counter()
    task_models = defaultdict(set)
    for path in trace_files:
        for task_id, model, resolved in connection.execute(
            "select instance_id, model, resolved from read_parquet(?)", [path]
        ).fetchall():
            task_id = task_id.casefold()
            attempts[task_id] += 1
            successes[task_id] += resolved is True
            model_rows[model] += 1
            model_resolved[model] += resolved is True
            if resolved is True:
                task_models[task_id].add(model)

    covered = attempts.keys() & task_metadata.keys()
    eligible = {task_id for task_id in covered
                if task_metadata[task_id][0].rsplit("/", 1)[-1].casefold() not in EVAL_REPOS}
    selected = {task_id for task_id in eligible if successes[task_id]}
    focused = {}
    broad = {}
    for task_id in selected:
        issue = task_metadata[task_id][1]
        if not issue.strip():
            continue
        narrow = focused_tags(title_of(issue))
        wide = sorted(set(tags(issue, STRICT_PATTERNS)) | set(tags(issue, FAMILY_PATTERNS)))
        if narrow:
            focused[task_id] = narrow
        if wide:
            broad[task_id] = wide

    report = {
        "trace_dataset": {"id": TRACES[0], "revision": TRACES[1], "view": "tool"},
        "task_dataset": {"id": TASKS[0], "revision": TASKS[1]},
        "trace_rows": sum(model_rows.values()),
        "distinct_trace_tasks": len(attempts),
        "metadata_matched_tasks": len(covered),
        "eligible_after_eval_repo_exclusion": len(eligible),
        "eligible_with_success": len(selected),
        "focused_success_tasks": len(focused),
        "broad_success_tasks": len(broad),
        "focused_family_counts": dict(Counter(tag for labels in focused.values() for tag in labels)),
        "models": {model: {"rows": model_rows[model], "resolved_rows": model_resolved[model],
                           "focused_success_tasks": sum(model in task_models[task_id] for task_id in focused)}
                   for model in sorted(model_rows)},
        "caveat": "Published success labels and lexical categories have not been independently validated; title matches need manual relevance review.",
    }
    output = Path("data/sft_seed/swe_smith_frontier_report.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    with Path("data/sft_seed/swe_smith_frontier_task_ids.jsonl").open("w") as stream:
        for task_id in sorted(selected):
            stream.write(json.dumps({
                "instance_id": task_id,
                "repo": task_metadata[task_id][0],
                "focused_tags": focused.get(task_id, []),
                "broad_tags": broad.get(task_id, []),
                "successful_teachers": sorted(task_models[task_id]),
            }, separators=(",", ":")) + "\n")
    print(json.dumps({key: report[key] for key in (
        "trace_rows", "distinct_trace_tasks", "metadata_matched_tasks", "eligible_with_success",
        "focused_success_tasks", "broad_success_tasks", "models"
    )}, indent=2))


if __name__ == "__main__":
    main()
