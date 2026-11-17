"""Admit normalized SFT records while protecting all 129 evaluation tasks.

Input JSONL rows contain ``source`` provenance and ``messages`` in the eventual
chat format. This is an admission and split gate, not an SFT trainer. Dataset
adapters should preserve the original task identity in ``source`` rather than
guessing it from a trajectory. A rejected row never reaches either output.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[2]
PROTECTED_IDS = ROOT / "benchmarks/task_ids.json"
PROTECTED_TASKS = ROOT / "data/tasks.jsonl"
REVISION = re.compile(r"[0-9a-f]{40}", re.IGNORECASE)
NUMBERED_TASK = re.compile(r"^([a-z][a-z0-9_-]*)[_-](\d+)$", re.IGNORECASE)


def normalized_text(value: str) -> str:
    return " ".join(re.findall(r"[\w]+", value.casefold()))


def text_digest(value: str) -> str:
    return hashlib.sha256(normalized_text(value).encode()).hexdigest()


def normalized_repo(value: str) -> str:
    value = value.strip().lower()
    if "://" in value:
        value = urlparse(value).path.strip("/")
    return value.strip("/").removesuffix(".git")


def url_identity(value: str) -> tuple[str, str] | None:
    path = urlparse(value).path.strip("/")
    parts = path.lower().split("/")
    if len(parts) >= 4 and parts[2] in {"issues", "pull", "pulls"} and parts[3].isdigit():
        return normalized_repo("/".join(parts[:2])), parts[3]
    return None


def protected_index(tasks: Iterable[dict], ids: Iterable[str]) -> dict:
    canonical = set(ids)
    task_list = list(tasks)
    if canonical != {task["instance_id"] for task in task_list}:
        raise ValueError("Protected task file does not match canonical task IDs")
    repos = {normalized_repo(task["repo"]) for task in task_list}
    commits = {(normalized_repo(task["repo"]), task["base_commit"].lower())
               for task in task_list if task.get("base_commit")}
    texts = {(normalized_repo(task["repo"]), text_digest(task["problem_statement"]))
             for task in task_list}
    titles = {(normalized_repo(task["repo"]), text_digest(task["problem_statement"].splitlines()[0]))
              for task in task_list}
    long_issue_texts = {normalized_text(task["problem_statement"]) for task in task_list
                        if len(normalized_text(task["problem_statement"])) >= 80}
    patches = {(normalized_repo(task["repo"]), hashlib.sha256(
        task["patch"].replace("\r\n", "\n").strip().encode()).hexdigest())
               for task in task_list if task.get("patch")}
    numbered = set()
    suffixes = set()
    for task in task_list:
        suffix = task["instance_id"].split("_", 1)[-1]
        if len(suffix) >= 8:
            suffixes.add((normalized_repo(task["repo"]), normalized_text(suffix).replace(" ", "")))
        match = NUMBERED_TASK.fullmatch(task["instance_id"])
        if match:
            numbered.add((normalized_repo(task["repo"]), match.group(2)))
    return {"ids": canonical, "lower_ids": {item.lower() for item in canonical},
            "repos": repos, "repo_by_name": {repo.split("/")[-1]: repo for repo in repos},
            "commits": commits,
            "texts": {issue for _, issue in texts}, "titles": titles,
            "patches": {digest for _, digest in patches},
            "numbered": numbered, "suffixes": suffixes,
            "long_issue_texts": long_issue_texts,
            "id_pattern": re.compile(r"(?<![a-z0-9_])(?:" + "|".join(
                re.escape(item.lower()) for item in sorted(canonical, key=len, reverse=True)) +
                r")(?![a-z0-9_])")}


def load_protected() -> dict:
    ids = json.loads(PROTECTED_IDS.read_text())
    tasks = (json.loads(line) for line in PROTECTED_TASKS.open() if line.strip())
    return protected_index(tasks, ids)


def rejection_reason(row: dict, protected: dict) -> str | None:
    if not isinstance(row, dict):
        return "invalid_record"
    source = row.get("source")
    if not isinstance(source, dict) or not isinstance(row.get("messages"), list) or not row["messages"]:
        return "missing_source_or_messages"
    if not all(isinstance(message, dict) and message.get("role") and
               (isinstance(message.get("content"), str) or
                (message.get("content") is None and isinstance(message.get("tool_calls"), list)))
               for message in row["messages"]):
        return "invalid_messages"
    if not all(isinstance(source.get(key), str) and source[key].strip()
               for key in ("dataset_id", "revision", "record_id", "repo", "task_text")):
        return "missing_provenance"
    if not REVISION.fullmatch(source["revision"]):
        return "unpinned_revision"
    if any(key in source and source[key] is not None and not isinstance(source[key], str)
           for key in ("instance_id", "base_commit", "pr_url", "issue_url", "patch")):
        return "invalid_identity"
    raw_repo = normalized_repo(source["repo"])
    if len(raw_repo.split("/")) != 2:
        return "invalid_repo"
    # Treat owner renames and forks of a protected project conservatively.
    repo = protected["repo_by_name"].get(raw_repo.split("/")[-1], raw_repo)
    instance_id = str(source.get("instance_id") or "").strip()
    base_commit = str(source.get("base_commit") or "").strip().lower()
    if base_commit and not REVISION.fullmatch(base_commit):
        return "invalid_base_commit"
    identity_urls = [str(source.get(key) or "") for key in ("pr_url", "issue_url")]
    identities = []
    for url in identity_urls:
        identity = url_identity(url)
        if identity:
            identity_repo, number = identity
            identities.append((protected["repo_by_name"].get(identity_repo.split("/")[-1], identity_repo),
                               number))
    if repo in protected["repos"] and not (instance_id or base_commit or identities):
        return "unknown_identity_in_eval_repo"
    if instance_id.lower() in protected["lower_ids"]:
        return "eval_instance_id"
    compact_id = normalized_text(instance_id).replace(" ", "")
    if any(compact_id.endswith(suffix) for protected_repo, suffix in protected["suffixes"]
           if protected_repo == repo):
        return "eval_instance_id_variant"
    # Numbered ID variants include forms such as fastapi__fastapi-5077.
    numbers = set(re.findall(r"(?<!\d)\d+(?!\d)", instance_id)) if instance_id else set()
    numbers.update(number for identity_repo, number in identities if identity_repo == repo)
    if any((repo, number) in protected["numbered"] for number in numbers):
        return "eval_issue_or_pr_number"
    if any((identity_repo, number) in protected["numbered"] for identity_repo, number in identities):
        return "eval_issue_or_pr_number"
    if any(identity_repo != repo for identity_repo, _ in identities):
        return "conflicting_identity"
    if base_commit and (repo, base_commit) in protected["commits"]:
        return "eval_base_commit"
    task_text = source["task_text"]
    if text_digest(task_text) in protected["texts"]:
        return "eval_issue_text"
    if (repo, text_digest(task_text.splitlines()[0])) in protected["titles"]:
        return "eval_issue_title"
    patch = source.get("patch")
    if isinstance(patch, str) and patch.strip():
        digest = hashlib.sha256(patch.replace("\r\n", "\n").strip().encode()).hexdigest()
        if digest in protected["patches"]:
            return "eval_reference_patch"
    message_text = "\n".join(
        (message.get("content") or "") + "\n" +
        (message.get('reasoning') or '') + '\n' +
        (message.get('reasoning_content') or '') + '\n' +
        json.dumps(message.get("tool_calls") or [], ensure_ascii=False)
        for message in row["messages"])
    if protected["id_pattern"].search(message_text.lower()):
        return "eval_instance_id_in_messages"
    normalized_messages = normalized_text(message_text)
    if any(issue in normalized_messages for issue in protected["long_issue_texts"]):
        return "eval_issue_text_in_messages"
    return None


def external_rejection_reason(row: dict, protected: dict) -> str | None:
    """The external distillation corpus excludes entire evaluation repositories."""
    reason = rejection_reason(row, protected)
    if reason:
        return reason
    if normalized_repo(row['source']['repo']).rsplit('/', 1)[-1] in protected['repo_by_name']:
        return 'eval_repository'
    return None


def admit_records(rows: Iterable[dict], protected: dict, *,
                  validation_fraction: float = 0.1, seed: int = 42) -> tuple[list[dict], list[dict], dict]:
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1)")
    train: list[dict] = []
    validation: list[dict] = []
    rejected: Counter[str] = Counter()
    seen_records: set[tuple[str, str, str]] = set()
    count = 0
    for row in rows:
        count += 1
        reason = rejection_reason(row, protected)
        if reason:
            rejected[reason] += 1
            continue
        source = row["source"]
        record_key = (source["dataset_id"], source["revision"], source["record_id"])
        if record_key in seen_records:
            rejected["duplicate_source_record"] += 1
            continue
        seen_records.add(record_key)
        # Hold out entire repositories to measure transfer to unseen codebases.
        raw_repo = normalized_repo(source["repo"])
        repo = protected["repo_by_name"].get(raw_repo.split("/")[-1], raw_repo)
        score = int.from_bytes(hashlib.sha256(f"{seed}\0{repo}".encode()).digest()[:8], "big") / 2**64
        (validation if score < validation_fraction else train).append(row)
    report = {"input_rows": count, "train_rows": len(train),
              "validation_rows": len(validation), "rejected_rows": sum(rejected.values()),
              "rejection_counts": dict(sorted(rejected.items())),
              "protected_task_count": len(protected["ids"]),
              "validation_fraction": validation_fraction, "seed": seed}
    return train, validation, report


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Normalized source JSONL")
    parser.add_argument("--train-out", type=Path, required=True)
    parser.add_argument("--val-out", type=Path, required=True)
    parser.add_argument("--report-out", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paths = [args.input, args.train_out, args.val_out, args.report_out]
    if len(set(path.resolve() for path in paths)) != len(paths):
        parser.error("Input and output paths must differ")
    with args.input.open() as source:
        rows = (json.loads(line) for line in source if line.strip())
        train, validation, report = admit_records(
            rows, load_protected(), validation_fraction=args.validation_fraction, seed=args.seed)
    write_jsonl(args.train_out, train)
    write_jsonl(args.val_out, validation)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
