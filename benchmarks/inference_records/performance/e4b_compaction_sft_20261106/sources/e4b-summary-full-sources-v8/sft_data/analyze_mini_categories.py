# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub>=0.34", "pyarrow==22.0.0"]
# ///
"""Count successful mini-SWE tasks matching the 129-task skill families.

Uses source issue statements only. Category labels are lexical screening hints, not
verified skill labels. Published teacher pass fraction is a separate difficulty
proxy, not the target model's difficulty or the eval atlas structural tier.
"""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

from build_seed import FAMILY_PATTERNS


ROOT = Path("data/sft_seed")
SOURCE_FILES = {
    "scale-swe": ("AweAI-Team/Scale-SWE", "0d25455417c08a04d14ae42ff9889b11aebad888",
                  [f"default/train/{index:04d}.parquet" for index in range(2)]),
    "swe-rebench-v2": ("nebius/SWE-rebench-V2", "475dd5e8703bb5fb22dd3c60b5d038b019eba1e0",
                        ["data/train-00000-of-00001.parquet"]),
    "swe-smith-py": ("SWE-bench/SWE-smith-py", "77cab9055d42ab4a5c25c89a8f937096db13558e",
                     [f"data/train-{index:05d}-of-00011.parquet" for index in range(11)]),
}

# High-specificity text cues, intentionally narrower than build_seed.py's broad
# sampling keywords. Multiple families can match one source task.
STRICT_TERMS = {
    "dependency_compatibility": r"\b(dependency injection|dependenc(?:y|ies)|inject(?:ed|ion)|pydantic|validator|validation|type hints?|typing|backward compatib\w*|version incompatib\w*)\b",
    "routing_lifecycle": r"\b(rout(?:e|er|ing)|middleware|lifespan|startup|shutdown|asgi|websocket|authentication|authorization|streaming response|streaming endpoint)\b",
    "api_contract": r"\b(openapi|json schema|api schema|response model|request body|query param(?:eter)?|serializ\w*|deserializ\w*)\b",
    "docs_release": r"\b(documentation|readme|changelog|release notes?|packaging|publishing|user guide|docs)\b",
    "rendering_widgets": r"\b(text wrapp?ing|word wrapp?ing|terminal width|unicode width|ansi|markup|markdown|column alignment|table rendering|rendered table|ellipsis|text alignment|rich text|terminal render\w*)\b",
    "console_interaction": r"\b(console|progress bar|interactive prompt|tty|stdout|stderr|terminal input|terminal output|live display)\b",
    "diagnostics_syntax": r"\b(traceback|stack trace|syntax highlight\w*|exception display|error display|diagnostic\w*|pretty error|highlighted code)\b",
    "http_semantics": r"\b(cookies?|http sessions?|http headers?|response headers?|request headers?|redirects?|query string|url pars\w*|status codes?|http request|http response)\b",
    "transport_connections": r"\b(transport|connection pool|socket|proxies?|tls|ssl|timeouts?|retr(?:y|ies)|http adapter)\b",
}
STRICT_PATTERNS = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in STRICT_TERMS.items()}
EVAL_REPOS = {"fastapi", "rich", "requests", "httpx"}


def read_metadata(kind, path):
    dataset, revision, _ = SOURCE_FILES[kind]
    local = hf_hub_download(dataset, path, repo_type="dataset", revision=revision)
    table = pq.ParquetFile(local).read(columns=["instance_id", "problem_statement", "repo"])
    print(f"metadata {kind} {path}: {table.num_rows} rows", flush=True)
    return kind, table.to_pylist()


def difficulty(attempts, passes):
    if attempts < 4:
        return "few_attempts"
    rate = passes / attempts
    if rate >= 0.5:
        return "frequently_solved"
    if rate >= 0.2:
        return "sometimes_solved"
    return "rarely_solved"


def tags(text, patterns):
    return [name for name, pattern in patterns.items() if pattern.search(text)]


def focused_tags(title):
    found = tags(title, STRICT_PATTERNS)
    if "api_contract" in found and not re.search(
        r"\b(openapi|json schema|api schema|response model|request body|query param(?:eter)?|"
        r"api|request|response|http|json|schema|param(?:eter)?)\b", title, re.IGNORECASE
    ):
        found.remove("api_contract")
    if "transport_connections" in found and not re.search(
        r"\b(transport|connection|socket|proxies?|tls|ssl|network|http adapter|httpx|requests?)\b",
        title, re.IGNORECASE
    ):
        found.remove("transport_connections")
    return found


def title_of(issue):
    for line in issue.splitlines():
        line = line.strip().lstrip("# ").strip()
        if line and line.casefold() not in {"title", "description", "summary", "problem statement"}:
            return line[:300]
    return ""


def main():
    nvidia = [json.loads(line) for line in (ROOT / "open_swe_mini_task_ids.jsonl").read_text().splitlines()]
    mini = [json.loads(line) for line in (ROOT / "mini_coder_task_ids.jsonl").read_text().splitlines()]
    nvidia_selected = {row["instance_id"].casefold(): row for row in nvidia
                       if row["language"] == "python" and row["resolved_attempts"]
                       and row["repo"].rsplit("/", 1)[-1].casefold() not in EVAL_REPOS}
    mini_selected = {row["instance_id"].casefold(): row for row in mini if row["verified_attempts"]}

    jobs = [(kind, path) for kind, (_, _, paths) in SOURCE_FILES.items() for path in paths]
    metadata = defaultdict(dict)
    with ThreadPoolExecutor(max_workers=6) as executor:
        for kind, rows in executor.map(lambda args: read_metadata(*args), jobs):
            for row in rows:
                key = row["instance_id"].casefold()
                metadata[kind][key] = row

    records = []
    coverage = Counter()
    for key, row in nvidia_selected.items():
        kind = "scale-swe" if any("scale-swe" in group for group in row["groups"]) else "swe-rebench-v2"
        source_row = metadata[kind].get(key)
        coverage[("nvidia", "matched_metadata")] += source_row is not None
        issue = ((source_row or {}).get("problem_statement") or "").strip()
        coverage[("nvidia", "nonempty_issue")] += bool(issue)
        records.append({"source": "nvidia", "instance_id": row["instance_id"], "repo": row["repo"],
                        "metadata_source": kind, "attempts": row["attempts"],
                        "passes": row["resolved_attempts"], "issue": issue})
    for key, row in mini_selected.items():
        source_row = metadata["swe-smith-py"].get(key)
        coverage[("mini_coder", "matched_metadata")] += source_row is not None
        issue = ((source_row or {}).get("problem_statement") or "").strip()
        coverage[("mini_coder", "nonempty_issue")] += bool(issue)
        records.append({"source": "mini_coder", "instance_id": row["instance_id"],
                        "repo": (source_row or {}).get("repo", ""), "metadata_source": "swe-smith-py" if source_row else None,
                        "attempts": row["attempts"], "passes": row["verified_attempts"], "issue": issue})

    by_source = defaultdict(lambda: {"strict_family": Counter(), "broad_family": Counter(),
                                 "strict_family_difficulty": defaultdict(Counter),
                                 "difficulty_all": Counter(), "difficulty_strict": Counter(),
                                 "strict_any": 0, "broad_any": 0, "nonempty": 0})
    screened = []
    for row in records:
        issue = row.pop("issue")
        title = title_of(issue)
        strict = focused_tags(title) if title else []
        broad = sorted(set(tags(issue, STRICT_PATTERNS)) | set(tags(issue, FAMILY_PATTERNS))) if issue else []
        diff = difficulty(row["attempts"], row["passes"])
        stats = by_source[row["source"]]
        stats["nonempty"] += bool(issue)
        stats["strict_any"] += bool(strict)
        stats["broad_any"] += bool(broad)
        stats["strict_family"].update(strict)
        stats["broad_family"].update(broad)
        for family in strict:
            stats["strict_family_difficulty"][family][diff] += 1
        stats["difficulty_all"][diff] += 1
        if strict:
            stats["difficulty_strict"][diff] += 1
        screened.append({**row, "title": title, "strict_tags": strict, "broad_tags": broad,
                         "teacher_difficulty_proxy": diff, "issue_available": bool(issue)})

    report = {"source_revisions": {kind: {"dataset": dataset, "revision": rev}
                                   for kind, (dataset, rev, _) in SOURCE_FILES.items()},
              "label_method": "strict=focused_title_keyword_v1; broad=union(issue_keyword_v1, build_seed.py FAMILY_PATTERNS)",
              "difficulty_method": "Published teacher pass fraction on >=4 attempts: >=0.5 frequent, >=0.2 sometimes, >0 rare; <4 attempts separate.",
              "selected_success_tasks": {"nvidia": len(nvidia_selected), "mini_coder": len(mini_selected)},
              "coverage": {source: {key: count for (s, key), count in coverage.items() if s == source}
                           for source in ("nvidia", "mini_coder")},
              "by_source": {source: {key: ({family: dict(counts) for family, counts in value.items()}
                                           if key == "strict_family_difficulty" else
                                           dict(value) if isinstance(value, Counter) else value)
                                     for key, value in stats.items()} for source, stats in by_source.items()},
              "total_strict_unique_tasks": sum(bool(row["strict_tags"]) for row in screened),
              "total_broad_unique_tasks": sum(bool(row["broad_tags"]) for row in screened),
              "limitation": "Lexical labels are unvalidated; missing issue text and repo-specific semantics cause misses and false matches."
              }
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "mini_category_report.json").write_text(json.dumps(report, indent=2) + "\n")
    with (ROOT / "mini_category_tasks.jsonl").open("w") as stream:
        for row in screened:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(json.dumps({"selected_success_tasks": report["selected_success_tasks"],
                      "total_strict_unique_tasks": report["total_strict_unique_tasks"],
                      "total_broad_unique_tasks": report["total_broad_unique_tasks"],
                      "coverage": report["coverage"]}, indent=2))


if __name__ == "__main__":
    main()
