# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub>=0.34", "pyarrow==22.0.0"]
# ///
"""Count task IDs in Kwai's mini-swe-agent-plus SWE-smith trajectories.

The final eight-character suffix is part of a SWE-smith task ID, so it is
retained. The same full task ID may have multiple different rollouts.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from huggingface_hub import HfApi, HfFileSystem
import pyarrow.parquet as pq


DATASET = "Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k"
REVISION = "750b2c11239fd5e32f97e6cfb9bf80fb9a9a2983"
OUTPUT = Path("data/sft_seed/kwai_mini_counts.json")
TASK_IDS_OUTPUT = Path("data/sft_seed/kwai_mini_task_ids.txt")


def read_ids(path):
    fs = HfFileSystem()
    with fs.open(f"datasets/{DATASET}@{REVISION}/{path}", "rb", block_size=1024 * 1024) as stream:
        return pq.ParquetFile(stream).read(columns=["instance_id"]).column(0).to_pylist()


def main():
    files = sorted(item.path for item in HfApi().list_repo_tree(
        DATASET, repo_type="dataset", revision=REVISION, recursive=True
    ) if item.path.endswith(".parquet"))
    assert len(files) == 47, f"Expected 47 shards, found {len(files)}"
    counts = Counter()
    with ThreadPoolExecutor(max_workers=6) as executor:
        for ids in executor.map(read_ids, files):
            counts.update(ids)
    report = {"dataset": DATASET, "revision": REVISION, "shards": len(files),
              "rows": sum(counts.values()), "distinct_task_ids": len(counts),
              "task_id": "full SWE-smith instance_id including final suffix",
              "tasks_with_multiple_rollouts": sum(count > 1 for count in counts.values()),
              "outcome": "No resolved/verified column is present in these Parquet records."}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    TASK_IDS_OUTPUT.write_text("\n".join(sorted(counts)) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
