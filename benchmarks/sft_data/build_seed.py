# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub>=0.34", "pyarrow==22.0.0"]
# ///
"""Build a small, pinned, evaluation-excluded SWE agent SFT seed corpus.

The outputs are conversation records, not a trainer-specific token stream. A
trainer must apply the target harness chat template and mask non-assistant
tokens. Run this script from any directory after installing huggingface_hub and
pyarrow; downloaded Parquet files stay in the normal Hugging Face cache.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

from admission import admit_records, load_protected, write_jsonl


DATASET_ID = "nvidia/Open-SWE-Traces"
REVISION = "f8fb5b3d2c787f85f8a00f5fe04fe3f1a11088ef"
SOURCE_FILES = tuple(
    f"data/minisweagent/qwen36_27b/swe-rebench-v2/train-{index:05d}-of-00022.parquet"
    for index in (0, 3, 6, 9)
)
ALLOWED_REPO_LICENSES = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause"}

# Strong terms only. Unmatched traces are retained as general repair candidates,
# never silently counted toward a narrow skill family.
FAMILY_TERMS = {
    "dependency_compatibility": r"\b(dependenc(?:y|ies)|injection|validator|type hints?|typing|compatib(?:le|ility)|migration|pydantic)\b",
    "routing_lifecycle": r"\b(rout(?:e|er|ing)|endpoint|middleware|lifespan|startup|shutdown|asgi|websocket|authentication|authorization|streaming)\b",
    "api_contract": r"\b(openapi|json schema|response model|request body|query param(?:eter)?|status codes?|serialization|deserialization)\b",
    "docs_release": r"\b(documentation|readme|changelog|release|publish|packaging|user guide|example code)\b",
    "rendering_widgets": r"\b(text wrapp?ing|line break|terminal width|unicode width|markdown|tables?|markup|highlighting|rendering|ellipsis|alignment)\b",
    "console_interaction": r"\b(console|progress bar|interactive|prompt|tty|stdout|stderr|terminal input|live display)\b",
    "diagnostics_syntax": r"\b(traceback|stack trace|syntax highlight|error message|exception display|debugg?ing|diagnostic|inspection)\b",
    "http_semantics": r"\b(cookies?|sessions?|headers?|redirects?|query string|http request|http response|url parsing|status codes?)\b",
    "transport_connections": r"\b(transport|connections?|sockets?|proxy|proxies|tls|ssl|timeout|retries|connection pool|adapter)\b",
}
FAMILY_PATTERNS = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in FAMILY_TERMS.items()}
QUOTAS = {
    "dependency_compatibility": 180,
    "routing_lifecycle": 105,
    "api_contract": 65,
    "docs_release": 35,
    "rendering_widgets": 130,
    "console_interaction": 75,
    "diagnostics_syntax": 85,
    "http_semantics": 75,
    "transport_connections": 50,
    "general_repair": 100,
}
EVAL_REPO_NAMES = {"fastapi", "rich", "requests", "httpx"}


def stable_key(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}\0{value}".encode()).hexdigest()


def issue_text(messages: list[dict]) -> str:
    user = next((item["content"] for item in messages if item["role"] == "user"), "")
    match = re.search(r"<pr_description>(.*?)</pr_description>", user, re.DOTALL | re.IGNORECASE)
    text = match.group(1).strip() if match else user.strip()
    return re.sub(r"^Consider the following PR description:\s*", "", text, flags=re.IGNORECASE).strip()


def normalize_messages(raw: list[dict], *, preserve_reasoning=False) -> list[dict] | None:
    result = []
    for message in raw:
        role = message.get("role")
        content = message.get("content")
        if role not in {"system", "user", "assistant", "tool"}:
            return None
        if isinstance(content, list):
            if not all(isinstance(block, dict) and block.get("type") == "text"
                       and isinstance(block.get("text"), str) for block in content):
                return None
            content = "\n".join(block["text"] for block in content)
        if content is None and role == "assistant" and message.get("tool_calls"):
            content = ""
        if not isinstance(content, str):
            return None
        normalized = {"role": role, "content": content}
        if preserve_reasoning and role == 'assistant':
            for field in ('reasoning', 'reasoning_content'):
                value = message.get(field)
                if value is not None and not isinstance(value, str):
                    return None
                if value:
                    normalized[field] = value
        if role == "assistant" and message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = call.get("function") or {}
                try:
                    arguments = json.loads(function["arguments"])
                except (KeyError, TypeError, json.JSONDecodeError):
                    return None
                if not isinstance(arguments, dict):
                    return None
                calls.append({"id": call.get("id"), "type": "function",
                              "function": {"name": function.get("name"), "arguments": arguments}})
            normalized["tool_calls"] = calls
        if role == "tool" and message.get("tool_call_ids"):
            normalized["tool_call_ids"] = message["tool_call_ids"]
        result.append(normalized)
    return result


def issue_shape(text: str) -> str:
    if re.search(r"Traceback \(most recent call last\)|```|steps to reproduce", text, re.IGNORECASE):
        return "reproduction"
    if len(text.split()) <= 15:
        return "short_or_title"
    return "prose"


def axes(text: str, messages: list[dict]) -> dict:
    # Match only the issue statement, never the teacher's solution or tool output.
    matches = {name: len(pattern.findall(text)) for name, pattern in FAMILY_PATTERNS.items()}
    family = max(matches, key=lambda name: (matches[name], QUOTAS[name])) if any(matches.values()) else "general_repair"
    return {"family": family, "family_tags": sorted(name for name, count in matches.items() if count),
            "label_method": "issue_keyword_v1", "issue_shape": issue_shape(text),
            "assistant_turns": sum(message["role"] == "assistant" for message in messages),
            "conversation_chars": sum(len(message["content"]) for message in messages)}


def candidate_rows() -> tuple[list[dict], dict]:
    rows: list[dict] = []
    skipped: Counter[str] = Counter()
    for filename in SOURCE_FILES:
        path = hf_hub_download(DATASET_ID, filename, repo_type="dataset", revision=REVISION)
        file = pq.ParquetFile(path)
        columns = ["instance_id", "repo", "license", "language", "trajectory_id", "messages", "resolved"]
        for batch in file.iter_batches(batch_size=128, columns=columns):
            for record in batch.to_pylist():
                if record["resolved"] != 1:
                    skipped["not_resolved"] += 1
                    continue
                if record["language"] != "python":
                    skipped["not_python"] += 1
                    continue
                if (record["license"] or "").casefold() not in ALLOWED_REPO_LICENSES:
                    skipped["repo_license_not_selected"] += 1
                    continue
                repo = record["repo"]
                if repo.rsplit("/", 1)[-1].casefold() in EVAL_REPO_NAMES:
                    skipped["evaluation_repo_quarantine"] += 1
                    continue
                messages = normalize_messages(record["messages"])
                if not isinstance(messages, list) or len(messages) < 4 or not any(m.get("role") == "assistant" for m in messages):
                    skipped["short_or_invalid_trace"] += 1
                    continue
                if not all(isinstance(m, dict) and m.get("role") in {"system", "user", "assistant", "tool"}
                           and isinstance(m.get("content"), str) for m in messages):
                    skipped["invalid_messages"] += 1
                    continue
                calls = [call for message in messages for call in message.get("tool_calls", [])]
                if not calls or any(call.get("function", {}).get("name") != "bash" for call in calls):
                    skipped["not_bash_tool_protocol"] += 1
                    continue
                text = issue_text(messages)
                meta = axes(text, messages)
                if not text or meta["conversation_chars"] > 100_000:
                    skipped["missing_issue_or_over_100k_chars"] += 1
                    continue
                rows.append({"source": {"dataset_id": DATASET_ID, "revision": REVISION,
                                        "record_id": record["trajectory_id"], "repo": repo,
                                        "instance_id": record["instance_id"], "task_text": text,
                                        "license": record["license"], "source_file": filename,
                                        "resolved": True},
                             "axes": meta, "messages": messages})
    return rows, dict(sorted(skipped.items()))


def select(rows: list[dict], *, seed: int) -> tuple[list[dict], dict]:
    ordered = sorted(rows, key=lambda row: stable_key(row["source"]["record_id"], seed))
    selected: list[dict] = []
    counts: Counter[str] = Counter()
    repo_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    seen_tasks: set[str] = set()
    for row in ordered:
        source = row["source"]
        family = row["axes"]["family"]
        task_key = source["repo"].casefold() + "\0" + " ".join(source["task_text"].casefold().split())
        if task_key in seen_tasks or counts[family] >= QUOTAS[family] or repo_counts[source["repo"]] >= 45:
            continue
        selected.append(row)
        seen_tasks.add(task_key)
        counts[family] += 1
        repo_counts[source["repo"]] += 1
        source_counts[source["dataset_id"]] += 1
    return selected, {"family_counts": dict(sorted(counts.items())),
                      "family_target": QUOTAS, "source_counts": dict(sorted(source_counts.items())),
                      "top_repos": repo_counts.most_common(15), "unique_repos": len(repo_counts)}


def ensure_validation_coverage(train: list[dict], validation: list[dict], *, seed: int) -> dict:
    """Reserve at least three external validation tasks per represented family."""
    val_counts = Counter(row["axes"]["family"] for row in validation)
    moved = Counter()
    for family in QUOTAS:
        while val_counts[family] < 3:
            by_repo: dict[str, list[dict]] = {}
            for row in train:
                by_repo.setdefault(row["source"]["repo"].casefold(), []).append(row)
            choices = [(repo, rows) for repo, rows in by_repo.items()
                       if any(row["axes"]["family"] == family for row in rows)]
            if not choices:
                break
            repo, rows = min(choices, key=lambda item: (len(item[1]), stable_key(item[0], seed + 1)))
            train[:] = [row for row in train if row["source"]["repo"].casefold() != repo]
            validation.extend(rows)
            val_counts.update(row["axes"]["family"] for row in rows)
            moved[family] += len(rows)
    return dict(sorted(moved.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/sft_seed"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    candidates, skipped = candidate_rows()
    protected = load_protected()
    admitted, _, admission_report = admit_records(candidates, protected, validation_fraction=0, seed=args.seed)
    selected, selection_report = select(admitted, seed=args.seed)
    train, validation, split_report = admit_records(selected, protected, validation_fraction=0.1, seed=args.seed)
    split_report["coverage_moves"] = ensure_validation_coverage(train, validation, seed=args.seed)
    split_report["train_rows"] = len(train)
    split_report["validation_rows"] = len(validation)
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "train.jsonl", train)
    write_jsonl(args.output / "validation.jsonl", validation)
    report = {"sources": [{"dataset_id": DATASET_ID, "revision": REVISION, "file": file,
                            "dataset_license": "cc-by-4.0"} for file in SOURCE_FILES],
              "candidates_after_basic_filters": len(candidates), "skipped": skipped,
              "admission": admission_report, "selection": selection_report, "split": split_report,
              "train_sha256": hashlib.sha256((args.output / "train.jsonl").read_bytes()).hexdigest(),
              "validation_sha256": hashlib.sha256((args.output / "validation.jsonl").read_bytes()).hexdigest()}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(args.output.resolve()), "train": len(train),
                      "validation": len(validation), "family_counts": selection_report["family_counts"]}))


if __name__ == "__main__":
    main()
