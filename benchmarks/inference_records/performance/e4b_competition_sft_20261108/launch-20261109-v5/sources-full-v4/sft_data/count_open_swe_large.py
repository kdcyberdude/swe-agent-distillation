# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub>=0.34", "pyarrow==22.0.0"]
# ///
"""Count successful large-teacher Open-SWE task IDs via Parquet ranges."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

from huggingface_hub import HfApi, HfFileSystem, hf_hub_download
import pyarrow.parquet as pq

from analyze_mini_categories import EVAL_REPOS, FAMILY_PATTERNS, STRICT_PATTERNS, focused_tags, tags, title_of


DATASET = "nvidia/Open-SWE-Traces"
REVISION = "f8fb5b3d2c787f85f8a00f5fe04fe3f1a11088ef"
TASK_DATASET = "nebius/SWE-rebench-V2"
TASK_REVISION = "475dd5e8703bb5fb22dd3c60b5d038b019eba1e0"
MODELS = {"qwen35_122b": ("Qwen3.5-122B", 26), "minimax_m25": ("MiniMax-M2.5", 37)}


def read_shard(path):
    fs = HfFileSystem()
    with fs.open(f"datasets/{DATASET}@{REVISION}/{path}", "rb", block_size=1024 * 1024) as stream:
        parquet = pq.ParquetFile(stream)
        rows = []
        for batch in parquet.iter_batches(batch_size=5000, columns=["instance_id", "repo", "language", "resolved"]):
            rows.extend(zip(*(column.to_pylist() for column in batch.columns)))
    return path, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(MODELS), default="qwen35_122b")
    args = parser.parse_args()
    model_name, expected_shards = MODELS[args.model]
    prefixes = (f"data/openhands/{args.model}/", f"data/sweagent/{args.model}/")
    paths = sorted(item.path for item in HfApi().list_repo_tree(
        DATASET, repo_type="dataset", revision=REVISION, recursive=True
    ) if item.path.endswith(".parquet") and item.path.startswith(prefixes))
    assert len(paths) == expected_shards, len(paths)
    task_file = hf_hub_download(TASK_DATASET, "data/train-00000-of-00001.parquet",
                                repo_type="dataset", revision=TASK_REVISION)
    issue_by_id = {row["instance_id"].casefold(): row["problem_statement"] or ""
                   for row in pq.ParquetFile(task_file).read(columns=["instance_id", "problem_statement"]).to_pylist()}

    attempt_counts = Counter()
    success_counts = Counter()
    model_success = defaultdict(set)
    stats = defaultdict(Counter)
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(read_shard, path) for path in paths]
        for future in as_completed(futures):
            path, rows = future.result()
            scaffold = path.split("/")[1]
            stats[scaffold]["rows"] += len(rows)
            for task_id, repo, language, resolved in rows:
                if language != "python" or repo.rsplit("/", 1)[-1].casefold() in EVAL_REPOS:
                    continue
                task_id = task_id.casefold()
                attempt_counts[task_id] += 1
                if resolved == 1:
                    success_counts[task_id] += 1
                    model_success[task_id].add(scaffold)
                    stats[scaffold]["eligible_python_resolved_rows"] += 1
            print(f"{len(rows)} {path}", flush=True)

    focused = {}
    broad = {}
    issue_coverage = 0
    for task_id in success_counts:
        issue = issue_by_id.get(task_id, "")
        issue_coverage += bool(issue)
        if not issue:
            continue
        narrow = focused_tags(title_of(issue))
        wide = sorted(set(tags(issue, STRICT_PATTERNS)) | set(tags(issue, FAMILY_PATTERNS)))
        if narrow:
            focused[task_id] = narrow
        if wide:
            broad[task_id] = wide

    report = {
        "dataset": DATASET, "revision": REVISION, "model": model_name, "shards": len(paths),
        "source_task_dataset": TASK_DATASET, "source_task_revision": TASK_REVISION,
        "scaffolds": {name: dict(counts) for name, counts in stats.items()},
        "eligible_python_tasks": len(attempt_counts),
        "eligible_python_success_tasks": len(success_counts),
        "successful_tasks_with_issue_text": issue_coverage,
        "focused_success_tasks": len(focused),
        "broad_success_tasks": len(broad),
        "focused_family_counts": dict(Counter(label for labels in focused.values() for label in labels)),
        "caveat": "Published success labels and lexical categories have not been independently audited; OpenHands and SWE-agent protocols need conversion.",
    }
    output = Path(f"data/sft_seed/open_swe_{args.model}_report.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    with Path(f"data/sft_seed/open_swe_{args.model}_task_ids.jsonl").open("w") as stream:
        for task_id in sorted(success_counts):
            stream.write(json.dumps({
                "instance_id": task_id, "attempts": attempt_counts[task_id],
                "resolved_attempts": success_counts[task_id],
                "successful_scaffolds": sorted(model_success[task_id]),
                "focused_tags": focused.get(task_id, []), "broad_tags": broad.get(task_id, []),
            }, separators=(",", ":")) + "\n")
    print(json.dumps({key: report[key] for key in (
        "eligible_python_tasks", "eligible_python_success_tasks", "successful_tasks_with_issue_text",
        "focused_success_tasks", "broad_success_tasks", "focused_family_counts"
    )}, indent=2))


if __name__ == "__main__":
    main()
