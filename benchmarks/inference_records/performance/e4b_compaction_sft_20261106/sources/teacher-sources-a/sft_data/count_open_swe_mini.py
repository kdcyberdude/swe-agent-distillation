# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub>=0.34", "pyarrow==22.0.0"]
# ///
"""Count source tasks in the published Open-SWE-Traces mini-SWE-agent files.

Reads only Parquet identity/status columns via HTTP ranges, not conversation text.
Counts are a pool inventory, not an admission decision for SFT.
"""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

from huggingface_hub import HfApi, HfFileSystem
import pyarrow.parquet as pq


DATASET = "nvidia/Open-SWE-Traces"
REVISION = "f8fb5b3d2c787f85f8a00f5fe04fe3f1a11088ef"
EVAL_REPOS = {"fastapi", "rich", "requests", "httpx"}
OUTPUT = Path("data/sft_seed/open_swe_mini_counts.json")
TASK_IDS_OUTPUT = Path("data/sft_seed/open_swe_mini_task_ids.jsonl")


def read_file(path):
    fs = HfFileSystem()
    uri = f"datasets/{DATASET}@{REVISION}/{path}"
    with fs.open(uri, "rb", block_size=1024 * 1024) as stream:
        parquet = pq.ParquetFile(stream)
        columns = ["instance_id", "repo", "license", "language", "resolved"]
        rows = []
        for batch in parquet.iter_batches(batch_size=5000, columns=columns):
            rows.extend(zip(*(column.to_pylist() for column in batch.columns)))
    return path, rows


def main():
    files = sorted(
        item.path for item in HfApi().list_repo_tree(DATASET, repo_type="dataset", revision=REVISION, recursive=True)
        if item.path.startswith("data/minisweagent/") and item.path.endswith(".parquet")
    )
    assert len(files) == 83, f"Expected 83 mini-SWE-agent shards, found {len(files)}"
    groups = defaultdict(lambda: {"rows": 0, "tasks": set(), "resolved_rows": 0, "resolved_tasks": set(),
                                  "python_rows": 0, "python_tasks": set(), "python_resolved_rows": 0,
                                  "python_resolved_tasks": set(), "eligible_python_resolved_tasks": set()})
    all_tasks = set()
    all_resolved_tasks = set()
    all_python_tasks = set()
    all_python_resolved_tasks = set()
    eligible_python_resolved_tasks = set()
    eval_repo_tasks = set()
    repo_licenses = Counter()
    observed_rows = 0
    task_records = {}
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(read_file, path) for path in files]
        for future in as_completed(futures):
            path, rows = future.result()
            group = "/".join(path.split("/")[2:4])
            stats = groups[group]
            stats["rows"] += len(rows)
            observed_rows += len(rows)
            for instance_id, repo, license_, language, resolved in rows:
                task = (str(repo).casefold(), str(instance_id).casefold())
                record = task_records.setdefault(task, {"instance_id": instance_id, "repo": repo,
                                                        "language": language, "attempts": 0,
                                                        "resolved_attempts": 0, "groups": {}})
                record["attempts"] += 1
                record["resolved_attempts"] += resolved == 1
                group_counts = record["groups"].setdefault(group, {"attempts": 0, "resolved": 0})
                group_counts["attempts"] += 1
                group_counts["resolved"] += resolved == 1
                stats["tasks"].add(task)
                all_tasks.add(task)
                if resolved == 1:
                    stats["resolved_rows"] += 1
                    stats["resolved_tasks"].add(task)
                    all_resolved_tasks.add(task)
                if language == "python":
                    stats["python_rows"] += 1
                    stats["python_tasks"].add(task)
                    all_python_tasks.add(task)
                    if resolved == 1:
                        stats["python_resolved_rows"] += 1
                        stats["python_resolved_tasks"].add(task)
                        all_python_resolved_tasks.add(task)
                        if repo.rsplit("/", 1)[-1].casefold() in EVAL_REPOS:
                            eval_repo_tasks.add(task)
                        else:
                            stats["eligible_python_resolved_tasks"].add(task)
                            eligible_python_resolved_tasks.add(task)
                            repo_licenses[(license_ or "unspecified").casefold()] += 1
            print(f"{len(rows):5d} {path}", flush=True)
    report = {
        "dataset": DATASET, "revision": REVISION, "shards": len(files), "rows": observed_rows,
        "identity": "(casefold(repo), casefold(instance_id))",
        "groups": {group: {key: len(value) if isinstance(value, set) else value
                            for key, value in stats.items()} for group, stats in sorted(groups.items())},
        "union": {"tasks": len(all_tasks), "resolved_tasks": len(all_resolved_tasks),
                  "python_tasks": len(all_python_tasks), "python_resolved_tasks": len(all_python_resolved_tasks),
                  "python_resolved_tasks_after_eval_repo_quarantine": len(eligible_python_resolved_tasks),
                  "python_resolved_tasks_in_eval_repos": len(eval_repo_tasks)},
        "license_record_counts_in_python_resolved_non_eval_repo_rows": dict(repo_licenses.most_common()),
        "limitations": "Published resolved flags not rerun; other admission filters and cross-dataset dedup not applied."
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    with TASK_IDS_OUTPUT.open("w") as stream:
        for task in sorted(task_records):
            stream.write(json.dumps(task_records[task], separators=(",", ":")) + "\n")
    print(json.dumps(report["union"], indent=2))


if __name__ == "__main__":
    main()
