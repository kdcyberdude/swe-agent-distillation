# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub>=0.34", "pyarrow==22.0.0"]
# ///
"""Materialize small, category-specific, bash-protocol SFT episodes.

The reviewed task list is category_selection.tsv. A source success flag is not
an independent rerun. No evaluation task, source gold patch, or reasoning field
is allowed into these files.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

from huggingface_hub import HfApi, hf_hub_download
import pyarrow.parquet as pq

from admission import admit_records, load_protected, write_jsonl
from build_seed import ALLOWED_REPO_LICENSES, EVAL_REPO_NAMES, issue_shape, issue_text, normalize_messages


DATASET = "nvidia/Open-SWE-Traces"
REVISION = "f8fb5b3d2c787f85f8a00f5fe04fe3f1a11088ef"
PREFIX = "data/minisweagent/qwen36_27b/"
SELECTION = Path(__file__).with_name("category_selection.tsv")
TEST_COMMAND = re.compile(r"(?:^|[\s;&|])(pytest|unittest|tox|nox)(?:[\s;&|]|$)|python\s+-m\s+pytest", re.I)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def selected_tasks() -> dict[str, dict]:
    rows = list(csv.DictReader(SELECTION.open(), delimiter="\t"))
    if not rows or any(set(row) != {"family", "instance_id", "subskill"} or not all(row.values()) for row in rows):
        raise ValueError("Invalid category selection")
    by_id = {row["instance_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("A task is assigned to multiple categories")
    return by_id


def source_files() -> list[str]:
    files = sorted(item.path for item in HfApi().list_repo_tree(
        DATASET, repo_type="dataset", revision=REVISION, path_in_repo=PREFIX, recursive=True
    ) if item.path.endswith(".parquet"))
    if len(files) != 39:
        raise ValueError(f"Expected 39 Qwen3.6 mini-SWE-agent shards, found {len(files)}")
    return files


def episode(record: dict, filename: str, selection: dict) -> tuple[dict | None, str]:
    if record["resolved"] != 1 or record["language"] != "python":
        return None, "not_successful_python"
    if record["repo"].rsplit("/", 1)[-1].casefold() in EVAL_REPO_NAMES:
        return None, "eval_repository"
    if (record["license"] or "").casefold() not in ALLOWED_REPO_LICENSES:
        return None, "repo_license"
    messages = normalize_messages(record["messages"])
    if not messages or len(messages) < 4 or [item["role"] for item in messages[:2]] != ["system", "user"]:
        return None, "invalid_messages"
    calls = [call for item in messages for call in item.get("tool_calls", [])]
    if not calls or any(call["function"]["name"] != "bash" or
                        not isinstance(call["function"]["arguments"].get("command"), str)
                        for call in calls):
        return None, "non_bash_protocol"
    for index, call in enumerate(calls):
        call["id"] = f"call_{index:04d}"
    text = issue_text(messages)
    if not text or sum(len(item["content"]) for item in messages) > 100_000:
        return None, "missing_issue_or_long_trace"
    model = "Qwen3.6-27B"
    row = {
        "source": {"dataset_id": DATASET, "revision": REVISION,
                   "record_id": record["trajectory_id"], "repo": record["repo"],
                   "instance_id": record["instance_id"], "task_text": text,
                   "source_file": filename, "license": record["license"],
                   "teacher_model": model, "resolved": True},
        "axes": {"family": selection["family"], "subskill": selection["subskill"],
                 "label_method": "reviewed_title_and_repo_v1", "issue_shape": issue_shape(text),
                 "assistant_turns": sum(item["role"] == "assistant" for item in messages)},
        "messages": messages,
    }
    return row, "ok"


def choose(candidates: list[dict]) -> dict:
    def quality(row: dict) -> tuple:
        commands = [call["function"]["arguments"]["command"] for item in row["messages"]
                    for call in item.get("tool_calls", [])]
        tested = any(TEST_COMMAND.search(command) for command in commands)
        chars = sum(len(item["content"]) for item in row["messages"])
        return (not tested, chars, row["source"]["record_id"])
    return min(candidates, key=quality)


def difficulty(attempts: int, successes: int) -> str:
    if attempts < 4:
        return "few_attempts"
    rate = successes / attempts
    if rate >= .5:
        return "frequently_solved"
    if rate >= .2:
        return "sometimes_solved"
    return "rarely_solved"


def split_by_repo(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    repo_rows: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        repo_rows[row["source"]["repo"].casefold()].append(row)
    val_repos = {repo for repo in repo_rows if int(digest(f"category_v1\0{repo}")[:8], 16) / 2**32 < .2}
    families = sorted({row["axes"]["family"] for row in rows})
    for family in families:
        while sum(row["axes"]["family"] == family for repo in val_repos for row in repo_rows[repo]) < 2:
            choices = [repo for repo in repo_rows.keys() - val_repos
                       if any(row["axes"]["family"] == family for row in repo_rows[repo])]
            if not choices:
                break
            repo = min(choices, key=lambda value: (len(repo_rows[value]), digest(value)))
            val_repos.add(repo)
    train = [row for row in rows if row["source"]["repo"].casefold() not in val_repos]
    validation = [row for row in rows if row["source"]["repo"].casefold() in val_repos]
    return train, validation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/sft_category_lora"))
    args = parser.parse_args()
    selected = selected_tasks()
    found: dict[str, list[dict]] = defaultdict(list)
    attempts: Counter[str] = Counter()
    successes: Counter[str] = Counter()
    rejection = Counter()
    for filename in source_files():
        local = hf_hub_download(DATASET, filename, repo_type="dataset", revision=REVISION)
        parquet = pq.ParquetFile(local)
        columns = ["instance_id", "repo", "license", "language", "trajectory_id", "messages", "resolved"]
        for batch in parquet.iter_batches(batch_size=128, columns=columns):
            for record in batch.to_pylist():
                item = selected.get(record["instance_id"])
                if item is None:
                    continue
                if record["language"] == "python":
                    attempts[record["instance_id"]] += 1
                    successes[record["instance_id"]] += record["resolved"] == 1
                row, reason = episode(record, filename, item)
                if row is None:
                    rejection[reason] += 1
                else:
                    found[record["instance_id"]].append(row)
        print(f"screened {filename}", flush=True)
    choices = [choose(found[task_id]) for task_id in selected if found.get(task_id)]
    for row in choices:
        task_id = row["source"]["instance_id"]
        row["source"]["teacher_attempts"] = attempts[task_id]
        row["source"]["teacher_resolved_attempts"] = successes[task_id]
        row["axes"]["teacher_success_rate"] = round(successes[task_id] / attempts[task_id], 4)
        row["axes"]["teacher_difficulty_proxy"] = difficulty(attempts[task_id], successes[task_id])
    admitted, _, gate = admit_records(choices, load_protected(), validation_fraction=0)
    train, validation = split_by_repo(admitted)
    if {row["source"]["repo"] for row in train} & {row["source"]["repo"] for row in validation}:
        raise AssertionError("Repository leakage")
    if {row["source"]["instance_id"] for row in train} & {row["source"]["instance_id"] for row in validation}:
        raise AssertionError("Task leakage")
    output = args.output
    for family in sorted({row["family"] for row in selected.values()}):
        directory = output / family
        directory.mkdir(parents=True, exist_ok=True)
        write_jsonl(directory / "train.jsonl", [row for row in train if row["axes"]["family"] == family])
        write_jsonl(directory / "validation.jsonl", [row for row in validation if row["axes"]["family"] == family])
    write_jsonl(output / "all_train.jsonl", train)
    write_jsonl(output / "all_validation.jsonl", validation)
    report = {
        "source": {"dataset_id": DATASET, "revision": REVISION, "teacher_model": "Qwen3.6-27B",
                   "agent": "mini-SWE-agent", "source_outcome": "published resolved=1"},
        "selection_rows": len(selected), "found_with_eligible_trace": len(choices),
        "missing_task_ids": [task_id for task_id in selected if not found.get(task_id)],
        "trace_rejection_counts": dict(rejection), "holdout_gate": gate,
        "train_episodes": len(train), "validation_episodes": len(validation),
        "train_repos": len({row["source"]["repo"] for row in train}),
        "validation_repos": len({row["source"]["repo"] for row in validation}),
        "teacher_difficulty_proxy": {
            "train": dict(Counter(row["axes"]["teacher_difficulty_proxy"] for row in train)),
            "validation": dict(Counter(row["axes"]["teacher_difficulty_proxy"] for row in validation)),
        },
        "families": {family: {"selected": sum(row["family"] == family for row in selected.values()),
                              "train": sum(row["axes"]["family"] == family for row in train),
                              "validation": sum(row["axes"]["family"] == family for row in validation)}
                     for family in sorted({row["family"] for row in selected.values()})},
        "selection_sha256": hashlib.sha256(SELECTION.read_bytes()).hexdigest(),
        "note": "Curated from issue titles and repository context; source resolution labels are not rerun."
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "build_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["families"], indent=2))


if __name__ == "__main__":
    main()
