# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub>=0.34", "pyarrow==22.0.0"]
# ///
"""Count graded SWE-smith tasks in the pinned mini-coder trajectory release."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from huggingface_hub import HfApi, HfFileSystem
import pyarrow.parquet as pq


DATASET = "ricdomolm/mini-coder-trajs-400k"
REVISION = "90b240e09807bbfdead1a18c0a861e2c2d20fa14"
OUTPUT = Path("data/sft_seed/mini_coder_counts.json")
TASK_IDS_OUTPUT = Path("data/sft_seed/mini_coder_task_ids.jsonl")


def read_file(path):
    fs = HfFileSystem()
    with fs.open(f"datasets/{DATASET}@{REVISION}/{path}", "rb", block_size=1024 * 1024) as stream:
        table = pq.ParquetFile(stream).read(columns=["instance_id", "verified", "model"])
        return zip(*(column.to_pylist() for column in table.columns))


def main():
    files = sorted(item.path for item in HfApi().list_repo_tree(
        DATASET, repo_type="dataset", revision=REVISION, recursive=True
    ) if item.path.endswith(".parquet"))
    assert len(files) == 60, f"Expected 60 shards, found {len(files)}"
    attempts, successes, models = Counter(), Counter(), Counter()
    with ThreadPoolExecutor(max_workers=6) as executor:
        for rows in executor.map(read_file, files):
            for instance_id, verified, model in rows:
                attempts[instance_id] += 1
                successes[instance_id] += verified is True
                models[model] += 1
    report = {"dataset": DATASET, "revision": REVISION, "shards": len(files),
              "rows": sum(attempts.values()), "distinct_task_ids": len(attempts),
              "verified_true_rows": sum(successes.values()),
              "tasks_with_verified_success": sum(count > 0 for count in successes.values()),
              "models": dict(models),
              "verified_meaning": "Publisher's nanoswe-trajs-v0 card: graded True = resolved task."}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    with TASK_IDS_OUTPUT.open("w") as stream:
        for instance_id in sorted(attempts):
            stream.write(json.dumps({"instance_id": instance_id, "attempts": attempts[instance_id],
                                     "verified_attempts": successes[instance_id]}, separators=(",", ":")) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
