"""Classify the public development tasks and write the task atlas."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "data/tasks.jsonl"
FOCUSED = ROOT / "benchmarks/focused_tasks.json"
TASK_INDEX = ROOT / "benchmarks/task_ids.json"
CALIBRATION = ROOT / "benchmarks/results/calibration"
ANALYSIS = ROOT / "benchmarks/results/analysis.csv"
RESULTS_DIR = ROOT / "benchmarks/results"
OUT_DIR = Path(__file__).resolve().parent
CATALOG = OUT_DIR / "catalog.json"
PAGE = OUT_DIR / "index.html"
PRIMARY_MODEL = "gemma-4-31b-it-qat-w4a16-ct"
PRIMARY_HARNESS = "mini-swe-agent"

LANGUAGE_BY_SUFFIX = {
    ".py": "Python", ".js": "JavaScript", ".jsx": "JavaScript",
    ".ts": "TypeScript", ".tsx": "TypeScript", ".go": "Go",
    ".rs": "Rust", ".java": "Java", ".rb": "Ruby",
    ".c": "C", ".cc": "C++", ".cpp": "C++", ".cxx": "C++",
    ".cs": "C#", ".php": "PHP", ".swift": "Swift",
    ".kt": "Kotlin", ".scala": "Scala", ".sh": "Shell",
    ".sql": "SQL",
}

EMOJI_INTENT = {
    "🐛": "bug_fix",
    "✨": "feature",
    "📝": "docs",
    "♻️": "refactor",
    "🔒️": "security",
    "🔒": "security",
    "🗑️": "deprecation",
    "➖": "deprecation",
    "⬆️": "dependency_upgrade",
    "🚸": "developer_experience",
    "🔊": "developer_experience",
    "👷": "tooling",
}

INTENT_LABEL = {
    "bug_fix": "Bug fix",
    "feature": "Feature",
    "docs": "Docs",
    "refactor": "Refactor",
    "security": "Security",
    "deprecation": "Deprecation or removal",
    "dependency_upgrade": "Dependency upgrade",
    "developer_experience": "Errors and warnings",
    "tooling": "Tooling",
    "performance": "Performance",
}

SUBSYSTEM_LABEL = {
    "dependency_injection": "Dependency injection",
    "openapi_schema": "OpenAPI schema",
    "routing": "Routing",
    "security_auth": "Security and auth",
    "responses": "Responses",
    "streaming": "Streaming and SSE",
    "application": "Application object",
    "parameters": "Parameters",
    "compatibility": "Framework compatibility",
    "exceptions": "Exceptions",
    "serialization": "Serialization",
    "documentation": "Docs and examples",
    "release_tooling": "Release tooling",
    "frontend_serving": "Frontend serving",
    "console": "Console",
    "text_layout": "Text measurement and wrapping",
    "markdown": "Markdown",
    "tables": "Tables",
    "syntax": "Syntax highlighting",
    "progress": "Progress and live display",
    "prompt": "Prompts",
    "diagnostics": "Tracebacks and inspection",
    "styling": "Styles and markup",
    "panels": "Panels",
    "widgets": "Other widgets",
    "request_response": "Request and response body",
    "sessions": "Sessions",
    "http_utils": "HTTP parsing helpers",
    "auth": "Auth",
    "exceptions_requests": "Exception types",
    "status_codes": "Status codes",
    "transport": "Transport adapters",
    "connection_handling": "Connection handling",
    "other": "Other",
}

FASTAPI_PREFIXES = (
    ("docs/", "documentation"),
    ("docs_src/", "documentation"),
    ("scripts/", "release_tooling"),
    ("fastapi/dependencies", "dependency_injection"),
    ("fastapi/security", "security_auth"),
    ("fastapi/openapi", "openapi_schema"),
    ("fastapi/routing.py", "routing"),
    ("fastapi/applications.py", "application"),
    ("fastapi/responses.py", "responses"),
    ("fastapi/sse.py", "streaming"),
    ("fastapi/exceptions.py", "exceptions"),
    ("fastapi/exception_handlers.py", "exceptions"),
    ("fastapi/params.py", "parameters"),
    ("fastapi/param_functions.py", "parameters"),
    ("fastapi/datastructures.py", "parameters"),
    ("fastapi/_compat", "compatibility"),
    ("fastapi/encoders.py", "serialization"),
    ("fastapi/middleware", "application"),
)

RICH_FILE = {
    "console.py": "console",
    "file_proxy.py": "console",
    "text.py": "text_layout",
    "cells.py": "text_layout",
    "segment.py": "text_layout",
    "_wrap.py": "text_layout",
    "align.py": "text_layout",
    "control.py": "text_layout",
    "ansi.py": "text_layout",
    "containers.py": "text_layout",
    "markdown.py": "markdown",
    "table.py": "tables",
    "box.py": "tables",
    "syntax.py": "syntax",
    "highlighter.py": "syntax",
    "lexer.py": "syntax",
    "progress.py": "progress",
    "live.py": "progress",
    "live_render.py": "progress",
    "_cell_widths.py": "text_layout",
    "spinner.py": "progress",
    "status.py": "progress",
    "bar.py": "progress",
    "prompt.py": "prompt",
    "traceback.py": "diagnostics",
    "pretty.py": "diagnostics",
    "_inspect.py": "diagnostics",
    "logging.py": "diagnostics",
    "repr.py": "diagnostics",
    "style.py": "styling",
    "color.py": "styling",
    "palette.py": "styling",
    "theme.py": "styling",
    "markup.py": "styling",
    "default_styles.py": "styling",
    "color_triplet.py": "styling",
    "terminal_theme.py": "styling",
    "emoji.py": "styling",
    "_emoji_replace.py": "styling",
    "_export_format.py": "syntax",
    "panel.py": "panels",
    "padding.py": "panels",
    "rule.py": "widgets",
    "columns.py": "widgets",
    "tree.py": "widgets",
    "layout.py": "widgets",
    "__main__.py": "diagnostics",
}

REQUESTS_FILE = {
    "models.py": "request_response",
    "sessions.py": "sessions",
    "utils.py": "http_utils",
    "auth.py": "auth",
    "cookies.py": "auth",
    "adapters.py": "transport",
    "exceptions.py": "exceptions_requests",
    "status_codes.py": "status_codes",
    "structures.py": "request_response",
    "help.py": "http_utils",
    "hooks.py": "sessions",
    "certs.py": "transport",
    "compat.py": "transport",
    "packages.py": "transport",
}

CONCERN_RULES = (
    ("async", r"\basync\b|\bawait\b"),
    ("typing", r"\bAnnotated\b|\bTypeAliasType\b|TYPE_CHECKING|from __future__ import annotations|stringified annotation"),
    ("pydantic", r"\bBaseModel\b|\bpydantic\b|\bValidationError\b|\bField\b"),
    ("openapi", r"openapi|swagger|json schema|\$ref|anyOf", ),
    ("dependency_injection", r"\bDepends\b|\bSecurity\b|dependency"),
    ("auth", r"\bOAuth\b|\bAuthorization\b|\bbasic\b|\bcredentials\b|\bscope"),
    ("json", r"\bjson\b|\bJSONResponse\b|\bORJSON\b|\bUJSON\b"),
    ("forms_files", r"\bUploadFile\b|\bForm\b|\bFile\b|_encode_files|multipart"),
    ("streaming", r"\bStreamingResponse\b|\bServerSent|\bSSE\b|\byield\b|EventSource"),
    ("headers", r"\bheader\b|\bContent-Type\b|\bcookie\b"),
    ("paths_urls", r"path_url|urljoin|urlsplit|netloc|\bURL\b"),
    ("exceptions", r"\braise\b|\bException\b|\bHTTPException\b|traceback|BrokenPipe"),
    ("regex", r"\bre\.(compile|search|match|sub)\b|regex"),
    ("unicode_width", r"grapheme|ZWJ|wide|east_asian|split_cells|double-width"),
    ("terminal", r"\bANSI\b|\bTTY\b|isatty|Console|\bmarkup\b"),
    ("deprecation", r"deprecat|warn\("),
    ("compatibility", r"starlette|urllib3|pydantic\.v1|python 3\.1"),
    ("wrapping", r"functools|partial|wraps|__wrapped__"),
    ("performance", r"import time|defer|lazy"),
)

SIZE_BINS = (
    (5, "tiny", "1–5 changed lines"),
    (30, "small", "6–30 changed lines"),
    (120, "medium", "31–120 changed lines"),
    (600, "large", "121–600 changed lines"),
    (10**9, "huge", "600+ changed lines"),
)


def parse_patch(patch: str) -> list[dict]:
    files: list[dict] = []
    current: dict | None = None
    for line in patch.splitlines():
        match = re.match(r"^--- a/(.+)$", line)
        if match and not line.startswith("--- a/dev/null") and "\t" not in line[:4]:
            # A new file header. Unified diffs in this set have no timestamps.
            if current and current["path"] == match.group(1) and not current["hunks"]:
                continue
            current = {
                "path": match.group(1),
                "added": 0,
                "deleted": 0,
                "hunks": 0,
                "new_file": False,
                "symbols": [],
                "diff_text": [],
            }
            files.append(current)
            continue
        if current is None:
            continue
        if line.startswith("@@"):
            current["hunks"] += 1
            header = line.split("@@")[-1].strip()
            symbol = re.split(r"\(", header)[0].strip()
            if symbol:
                current["symbols"].append(symbol[:80])
            span = re.search(r"@@ -(\d+),(\d+)", line)
            if span and span.group(1) == "0" and span.group(2) == "0":
                current["new_file"] = True
            continue
        if line.startswith("+") and not line.startswith("+++"):
            current["added"] += 1
            current["diff_text"].append(line[1:])
        elif line.startswith("-") and not line.startswith("---"):
            current["deleted"] += 1
            current["diff_text"].append(line[1:])
    return files


def subsystem_for(path: str) -> str:
    name = path.rsplit("/", 1)[-1]
    for prefix, label in FASTAPI_PREFIXES:
        if path.startswith(prefix):
            return label
    if path.startswith("fastapi/"):
        return "application"
    if name in RICH_FILE and (path.startswith("rich/") or "/rich/" in path):
        return RICH_FILE[name]
    if name in REQUESTS_FILE and "requests/" in path:
        return REQUESTS_FILE[name]
    if "/_unicode_data/" in path or path.endswith("/_unicode_data.py"):
        return "text_layout"
    if path.startswith("src/httpx/") or path.startswith("src/ahttpx/"):
        return "connection_handling"
    if path.startswith(("docs/", "docs_src/")):
        return "documentation"
    if path.startswith("tests/"):
        return "other"
    return "other"


def size_tier(changed: int) -> tuple[str, str]:
    previous = 0
    for limit, key, label in SIZE_BINS:
        if changed <= limit:
            return key, label if previous else label
        previous = limit
    return "huge", "600+ changed lines"


def intent_of(title: str, files: list[dict]) -> tuple[str, str]:
    stripped = title.strip()
    for emoji, intent in EMOJI_INTENT.items():
        if stripped.startswith(emoji):
            return intent, f"title prefix {emoji}"
    low = stripped.lower()
    added = sum(f["added"] for f in files)
    deleted = sum(f["deleted"] for f in files)
    rules = (
        ("performance", r"\bperf\b|import time|speedup"),
        ("docs", r"\bdocs?\b|documentation|example of"),
        ("deprecation", r"deprecat|drop support|remove support"),
        ("security", r"\bsecurity\b|\bauth"),
        ("refactor", r"\brefactor\b"),
        ("dependency_upgrade", r"\bupgrade\b|\bbump\b"),
        ("tooling", r"\brelease\b|\bci\b"),
        ("dependency_upgrade", r"urllib3|starlette"),
        ("bug_fix", r"\bfix\b|\bbug\b|\berror\b|\bexception\b|\binfinite loop\b|\bcrash|\bbroken pipe\b"),
        ("feature", r"\badd\b|\bsupport\b|\ballow\b|\bimplement\b"),
    )
    for intent, pattern in rules:
        if re.search(pattern, low):
            if intent == "feature" and re.search(r"\bfix\b", low):
                continue
            return intent, f"title matches {pattern}"
    if deleted > added * 3 and deleted >= 20:
        return "deprecation", "patch is mostly deletions"
    if added > max(30, deleted * 3):
        return "feature", "patch is mostly insertions"
    return "bug_fix", "default: small behavioral edit"


def statement_shape(text: str) -> tuple[str, str]:
    words = re.findall(r"[A-Za-z0-9_'`./-]{2,}", text)
    fences = text.count("```")
    template = bool(re.search(r"## (Description|Checklist|Summary)|AI Disclaimer|GitHub Discussion", text))
    repro = fences >= 2 or "Traceback" in text or "Minimal reproducible" in text
    if template and repro:
        return "pr_with_repro", "PR template plus a code sample or traceback"
    if template:
        return "pr_writeup", "PR template sections"
    if repro:
        return "repro", "code sample or traceback"
    if len(words) < 25:
        return "title_only", f"{len(words)} words"
    return "short_prose", f"{len(words)} words of prose"


def concerns_of(title: str, files: list[dict]) -> list[str]:
    blob = title + "\n" + "\n".join(line for f in files for line in f["diff_text"])
    found = []
    for name, pattern in CONCERN_RULES:
        if re.search(pattern, blob, re.I):
            found.append(name)
    return found


def localization(text: str, files: list[dict]) -> dict:
    low = text.lower()
    basenames = [f["path"].rsplit("/", 1)[-1] for f in files]
    named_files = [name for name in basenames if name.lower() in low]
    symbols = []
    for f in files:
        for symbol in f["symbols"]:
            token = symbol.split()[-1].strip(".:")
            if len(token) >= 4 and token.lower() in low:
                symbols.append(token)
    issue_refs = re.findall(r"#\d{3,6}", text)
    return {
        "names_file": bool(named_files),
        "named_files": named_files[:6],
        "names_symbol": bool(symbols),
        "named_symbols": symbols[:6],
        "issue_refs": issue_refs[:4],
        "cue": (
            "file_and_symbol" if named_files and symbols else
            "file" if named_files else
            "symbol" if symbols else
            "issue_link" if issue_refs else
            "none"
        ),
    }


def test_profile(files: list[dict]) -> dict:
    text = "\n".join(line for f in files for line in f["diff_text"])
    tests = re.findall(r"^def (test_\w+)", text, re.M)
    return {
        "files": len(files),
        "added": sum(f["added"] for f in files),
        "deleted": sum(f["deleted"] for f in files),
        "new_files": sum(f["new_file"] for f in files),
        "test_functions": len(tests),
        "parametrized": "pytest.mark.parametrize" in text or "@parametrize" in text,
        "paths": [f["path"] for f in files],
    }


def structural_complexity(
    changed: int,
    files: int,
    hunks: int,
    locality: str,
    localization_cue: str,
    concerns: list[str],
    tests: dict,
    subsystem_count: int,
) -> dict:
    if changed <= 30 and files <= 1:
        footprint = 0
    elif changed <= 120 and files <= 3:
        footprint = 1
    else:
        footprint = 2

    if locality == "cross_subsystem" or files >= 4:
        spread = 2
    elif locality == "single_hunk":
        spread = 0
    else:
        spread = 1

    localization_score = {
        "file_and_symbol": 0,
        "file": 1,
        "symbol": 1,
        "issue_link": 1,
        "none": 2,
    }.get(localization_cue, 1)

    concern_count = len(concerns)
    interactions = 0 if concern_count <= 1 else 1 if concern_count <= 3 else 2

    test_files = tests["files"]
    test_functions = tests["test_functions"]
    if test_files >= 3 or test_functions >= 8:
        verification = 2
    elif test_files >= 2 or test_functions >= 3 or tests["parametrized"]:
        verification = 1
    else:
        verification = 0

    dimensions = [
        {
            "id": "patch_footprint",
            "label": "Patch footprint",
            "score": footprint,
            "evidence": f"{changed:,} changed lines across {files} file(s)",
        },
        {
            "id": "edit_spread",
            "label": "Edit spread",
            "score": spread,
            "evidence": f"{subsystem_count} subsystem(s), {hunks} hunk(s)",
        },
        {
            "id": "issue_localization",
            "label": "Issue localization",
            "score": localization_score,
            "evidence": {
                "file_and_symbol": "Issue names a changed file and symbol",
                "file": "Issue names a changed file",
                "symbol": "Issue names a changed symbol",
                "issue_link": "Issue gives a reference but no changed file or symbol",
                "none": "Issue does not name a changed file or symbol",
            }.get(localization_cue, "Localization evidence is partial"),
        },
        {
            "id": "concern_breadth",
            "label": "Technical concern breadth",
            "score": interactions,
            "evidence": (
                f"{concern_count} tagged concern(s): {', '.join(concerns)}"
                if concerns else "No tagged concerns in the title or patch"
            ),
        },
        {
            "id": "verification_surface",
            "label": "Verification surface",
            "score": verification,
            "evidence": (
                f"{test_files} test file(s), {test_functions} test function(s)"
                + (", parametrized" if tests["parametrized"] else "")
            ),
        },
    ]
    score = sum(dimension["score"] for dimension in dimensions)
    tier = "easy" if score <= 2 else "medium" if score <= 5 else "hard" if score <= 8 else "complex"
    return {"score": score, "max_score": 10, "tier": tier, "dimensions": dimensions}


def operation_of(files: list[dict]) -> str:
    if files and all(f["new_file"] for f in files):
        return "new_file"
    added = sum(f["added"] for f in files)
    deleted = sum(f["deleted"] for f in files)
    changed = added + deleted
    if changed <= 2:
        return "one_or_two_lines"
    if deleted > added * 3 and deleted >= 15:
        return "deletion_heavy"
    if added > max(20, deleted * 4):
        return "insertion_heavy"
    return "modification"


def quarter(created: str) -> str:
    year, month = int(created[:4]), int(created[5:7])
    return f"{year} Q{(month - 1) // 3 + 1}"


def load_eval(calibration: dict[str, dict]) -> tuple[dict[str, list[dict]], list[str], list[str]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    models: set[str] = set()
    harnesses: set[str] = set()
    if ANALYSIS.exists():
        with ANALYSIS.open() as handle:
            for row in csv.DictReader(handle):
                if row.get("model") and row["model"] != "model":
                    models.add(row["model"])
                if row.get("harness") and row["harness"] != "harness":
                    harnesses.add(row["harness"])
    known_harnesses = harnesses | {PRIMARY_HARNESS}
    for model_dir in RESULTS_DIR.iterdir() if RESULTS_DIR.exists() else ():
        if not model_dir.is_dir():
            continue
        for harness_dir in model_dir.iterdir():
            if not harness_dir.is_dir() or harness_dir.name not in known_harnesses:
                continue
            models.add(model_dir.name)
            harnesses.add(harness_dir.name)
            for path in harness_dir.glob("*/result.json"):
                try:
                    record = json.loads(path.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                status = record.get("status")
                if status not in {"complete", "timeout"}:
                    continue
                instance_id = record.get("instance_id") or path.parent.name
                calib = calibration.get(instance_id, {})
                strict = (
                    calib.get("resolved") is True
                    and not calib.get("excluded_tests")
                    and calib.get("grader_version") == record.get("grader_version")
                    and calib.get("grader_image_id") == record.get("grader_image_id")
                )
                usage = record.get("usage") or {}
                peak = _num(usage.get("peak_prompt_tokens"))
                context = _num(record.get("context_window"))
                grouped[instance_id].append({
                    "model": model_dir.name,
                    "harness": harness_dir.name,
                    "status": status,
                    "resolved": status == "complete" and (record.get("verification") or {}).get("resolved") is True,
                    "strict": strict,
                    "failure_reason": ((record.get("verification") or {}).get("failure_stage") or record.get("error_type") or "")[:160],
                    "elapsed_seconds": _num(record.get("elapsed_seconds")),
                    "peak_context_fraction": peak / context if peak is not None and context else None,
                    "peak_prompt_tokens": peak,
                    "context_window": context,
                    "prompt_tokens": _num(usage.get("prompt_tokens")),
                    "completion_tokens": _num(usage.get("completion_tokens")),
                })
    return grouped, sorted(models), sorted(harnesses)


def _num(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def load_calibration() -> dict[str, dict]:
    found = {}
    if not CALIBRATION.exists():
        return found
    for path in CALIBRATION.glob("*/result.json"):
        try:
            record = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        ref = record.get("reference_patch") or {}
        found[record.get("instance_id") or path.parent.name] = {
            "resolved": ref.get("resolved") is True,
            "excluded_tests": ref.get("excluded_tests") or [],
            "grader_version": record.get("grader_version"),
            "grader_image_id": record.get("grader_image_id"),
        }
    return found


def load_task_index(task_ids: set[str]) -> dict[str, int]:
    """Keep task numbers stable when experiments or the task set change."""
    ordered_ids = json.loads(TASK_INDEX.read_text())
    if len(ordered_ids) != len(set(ordered_ids)):
        raise ValueError(f"Duplicate instance IDs in {TASK_INDEX}")
    new_ids = sorted(task_ids - set(ordered_ids))
    if new_ids:
        ordered_ids.extend(new_ids)
        TASK_INDEX.write_text(json.dumps(ordered_ids, indent=2) + "\n")
    return {instance_id: index for index, instance_id in enumerate(ordered_ids, 1)}


def language_of(task: dict, patch_files: list[dict]) -> str:
    if task.get("language"):
        return str(task["language"])
    changed = Counter()
    for file in patch_files:
        language = LANGUAGE_BY_SUFFIX.get(Path(file["path"]).suffix.lower())
        if language:
            changed[language] += max(1, file["added"] + file["deleted"])
    return changed.most_common(1)[0][0] if changed else "Unknown"


def classify() -> dict:
    tasks = [json.loads(line) for line in TASKS.open()]
    focused = {}
    if FOCUSED.exists():
        manifest = json.loads(FOCUSED.read_text())
        focused = {item["instance_id"]: item for item in manifest.get("tasks", [])}
    task_ids = {task["instance_id"] for task in tasks}
    if len(task_ids) != len(tasks):
        raise ValueError(f"Duplicate instance IDs in {TASKS}")
    atlas_index = load_task_index(task_ids)
    calibration = load_calibration()
    evaluations, eval_models, eval_harnesses = load_eval(calibration)
    catalog = []
    for task in tasks:
        patch_files = parse_patch(task["patch"])
        test_files = parse_patch(task["test_patch"])
        added = sum(f["added"] for f in patch_files)
        deleted = sum(f["deleted"] for f in patch_files)
        changed = added + deleted
        by_sub: Counter[str] = Counter()
        library_sub: Counter[str] = Counter()
        for f in patch_files:
            label = subsystem_for(f["path"])
            lines = f["added"] + f["deleted"]
            by_sub[label] += lines
            if f["path"].startswith(("fastapi/", "rich/", "src/")):
                library_sub[label] += lines
        primary, primary_lines = ("other", 0)
        pool = library_sub.most_common() or [
            item for item in by_sub.most_common() if item[0] not in {"documentation", "release_tooling"}
        ] or by_sub.most_common()
        if pool:
            primary, primary_lines = pool[0]
        secondary = [name for name, _ in by_sub.most_common() if name != primary]
        title = task["problem_statement"].splitlines()[0][:180]
        intent, intent_why = intent_of(title, patch_files)
        shape, shape_why = statement_shape(task["problem_statement"])
        local = localization(task["problem_statement"], patch_files)
        size_key, size_label = size_tier(changed)
        n_files = len(patch_files)
        if n_files <= 1 and sum(f["hunks"] for f in patch_files) <= 1:
            locality = "single_hunk"
        elif n_files <= 1:
            locality = "single_file"
        elif len({subsystem_for(f["path"]) for f in patch_files}) == 1:
            locality = "multi_file_same_subsystem"
        else:
            locality = "cross_subsystem"
        runs = evaluations.get(task["instance_id"], [])
        strict_runs = [run for run in runs if run["strict"]]
        resolved = sum(run["resolved"] for run in strict_runs)
        calib = calibration.get(task["instance_id"], {})
        words = re.findall(r"[A-Za-z0-9_'`./-]{2,}", task["problem_statement"])
        task_concerns = concerns_of(title, patch_files)
        tests = test_profile(test_files)
        complexity = structural_complexity(
            changed=changed,
            files=n_files,
            hunks=sum(f["hunks"] for f in patch_files),
            locality=locality,
            localization_cue=local["cue"],
            concerns=task_concerns,
            tests=tests,
            subsystem_count=len({subsystem_for(f["path"]) for f in patch_files}),
        )
        catalog.append({
            "atlas_index": atlas_index[task["instance_id"]],
            "instance_id": task["instance_id"],
            "repo": task["repo"].split("/")[-1],
            "repo_full": task["repo"],
            "language": language_of(task, patch_files),
            "created_at": task["created_at"][:10],
            "quarter": quarter(task["created_at"]),
            "title": title,
            "words": len(words),
            "chars": len(task["problem_statement"]),
            "intent": intent,
            "intent_why": intent_why,
            "subsystem": primary,
            "subsystem_lines": primary_lines,
            "also_subsystems": secondary[:4],
            "concerns": task_concerns,
            "size": size_key,
            "size_label": size_label,
            "changed_lines": changed,
            "added": added,
            "deleted": deleted,
            "files": n_files,
            "hunks": sum(f["hunks"] for f in patch_files),
            "paths": [f["path"] for f in patch_files],
            "symbols": [s for f in patch_files for s in f["symbols"]][:8],
            "operation": operation_of(patch_files),
            "locality": locality,
            "statement": shape,
            "statement_why": shape_why,
            "localization": local["cue"],
            "named_files": local["named_files"],
            "named_symbols": local["named_symbols"],
            "issue_refs": local["issue_refs"],
            "tests": tests,
            "complexity": complexity,
            "complexity_tier": complexity["tier"],
            "focused": task["instance_id"] in focused,
            "focused_tier": focused.get(task["instance_id"], {}).get("size_tier"),
            "calibration_resolved": calib.get("resolved"),
            "excluded_tests": calib.get("excluded_tests") or [],
            "strict_calibration": calib.get("resolved") is True and not calib.get("excluded_tests"),
            "eval_finished": len(strict_runs),
            "eval_resolved": resolved,
            "eval_runs": strict_runs,
            "problem_statement": task["problem_statement"],
        })
    return {
        "source": "data/tasks.jsonl",
        "task_count": len(catalog),
        "labels": {
            "intent": INTENT_LABEL,
            "subsystem": SUBSYSTEM_LABEL,
            "complexity_tier": {
                "easy": "Easy",
                "medium": "Medium",
                "hard": "Hard",
                "complex": "Complex",
            },
        },
        "evaluation_selectors": evaluation_selectors(catalog, eval_models, eval_harnesses),
        "axes": axis_notes(),
        "tasks": catalog,
        "summary": summarize(catalog),
    }


def evaluation_selectors(catalog: list[dict], models: list[str], harnesses: list[str]) -> dict:
    if not models or not harnesses:
        runs = [run for task in catalog for run in task["eval_runs"]]
        models = sorted(set(models) | {run["model"] for run in runs})
        harnesses = sorted(set(harnesses) | {run["harness"] for run in runs})
    default_model = PRIMARY_MODEL if PRIMARY_MODEL in models else (models[0] if models else "")
    default_harness = PRIMARY_HARNESS if PRIMARY_HARNESS in harnesses else (harnesses[0] if harnesses else "")
    return {
        "models": ([default_model] if default_model else []) + [model for model in models if model != default_model],
        "harnesses": ([default_harness] if default_harness else []) + [harness for harness in harnesses if harness != default_harness],
        "default_model": default_model,
        "default_harness": default_harness,
    }


def axis_notes() -> list[dict]:
    return [
        {"id": "repo", "field": "repo", "title": "Repository",
         "note": "The four public development repositories. FastAPI and Rich dominate; HTTPX is a single task."},
        {"id": "language", "field": "language", "title": "Language",
         "note": "Uses task language metadata when available; otherwise inferred from code files in the reference patch."},
        {"id": "intent", "field": "intent", "title": "Change intent",
         "note": "What kind of change the reference patch is. FastAPI titles use a conventional emoji prefix. Other titles are classified from the first line, with the patch shape as a fallback."},
        {"id": "subsystem", "field": "subsystem", "title": "Subsystem",
         "note": "The area of the repository that absorbs the most changed lines. This is the skill a synthetic trace would be practicing."},
        {"id": "size", "field": "size", "title": "Patch size",
         "note": "Added plus deleted lines in the reference patch, excluding the test patch. The agent never sees this patch; the size is a difficulty proxy."},
        {"id": "locality", "field": "locality", "title": "Edit locality",
         "note": "Whether the reference edit sits in one hunk, one file, one subsystem, or crosses subsystems."},
        {"id": "operation", "field": "operation", "title": "Edit operation",
         "note": "New file, a one-or-two-line edit, an insertion-heavy change, a deletion-heavy change, or a mixed modification."},
        {"id": "statement", "field": "statement", "title": "Issue shape",
         "note": "How much the prompt tells the agent. Title-only issues and PR writeups are different training targets."},
        {"id": "localization", "field": "localization", "title": "Localization cues",
         "note": "Whether the issue text names a file or symbol that the reference patch actually changes."},
        {"id": "quarter", "field": "quarter", "title": "When the task was created",
         "note": "created_at on the task record. Recent FastAPI work is over-represented relative to older Requests and Rich issues."},
        {"id": "focused", "field": "focused", "title": "Focused comparison set",
         "note": "The frozen 48-task harness and model comparison. Keep these IDs out of any training set used to choose that harness."},
        {"id": "complexity_tier", "field": "complexity_tier", "title": "Structural complexity",
         "note": "A 0–10 structural score across patch footprint, edit spread, issue localization, technical concern breadth, and verification surface. Scores 0–2 are Easy, 3–5 Medium, 6–8 Hard, and 9–10 Complex. This is a sorting aid, not an observed model difficulty."},
    ]


def summarize(catalog: list[dict]) -> dict:
    def counts(field: str) -> list[dict]:
        counter = Counter(task[field] if not isinstance(task[field], bool) else ("yes" if task[field] else "no")
                          for task in catalog)
        return [{"key": key, "n": n} for key, n in counter.most_common()]

    concern = Counter(tag for task in catalog for tag in task["concerns"])
    cells = Counter((task["repo"], task["subsystem"], task["intent"]) for task in catalog)
    gap_rows = []
    for (repo, subsystem, intent), n in cells.most_common():
        gap_rows.append({"repo": repo, "subsystem": subsystem, "intent": intent, "n": n})
    finished = [task for task in catalog if task["eval_finished"]]
    return {
        "repo": counts("repo"),
        "language": counts("language"),
        "intent": counts("intent"),
        "subsystem": counts("subsystem"),
        "size": counts("size"),
        "locality": counts("locality"),
        "operation": counts("operation"),
        "statement": counts("statement"),
        "localization": counts("localization"),
        "quarter": counts("quarter"),
        "focused": counts("focused"),
        "complexity_tier": counts("complexity_tier"),
        "concerns": [{"key": key, "n": n} for key, n in concern.most_common()],
        "cells": gap_rows,
        "eval": {
            "tasks_with_a_finished_strict_run": len(finished),
            "finished_strict_runs": sum(task["eval_finished"] for task in catalog),
            "resolved_strict_runs": sum(task["eval_resolved"] for task in catalog),
            "strict_calibrated": sum(task["strict_calibration"] for task in catalog),
            "calibrated_with_exclusions": sum(
                task["calibration_resolved"] is True and not task["strict_calibration"] for task in catalog
            ),
        },
    }


def main() -> None:
    catalog = classify()
    CATALOG.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
    PAGE.write_text(render(catalog))
    print(f"Wrote {catalog['task_count']} tasks to {CATALOG}")
    print(f"Wrote {PAGE}")


def render(catalog: dict) -> str:
    payload = json.dumps(catalog, ensure_ascii=False).replace("</", "<\\/")
    return HTML.replace("__ATLAS__", payload)


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Task atlas</title>
<style>
  :root {
    color-scheme: light;
    --ink: #182230;
    --muted: #667085;
    --line: #e4e7ec;
    --background: #f7f9fc;
    --surface: #ffffff;
    --soft: #f2f5f9;
    --accent: #315ea8;
    --accent-soft: #edf3fc;
    --pass: #176347;
    --pass-bg: #edf8f1;
    --pass-line: #b9dec8;
    --fail: #a13d35;
    --fail-bg: #fff2f0;
    --fail-line: #edc7c1;
    --mixed: #8a640f;
    --mixed-bg: #fff8e9;
    --mixed-line: #ead9ad;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; min-height: 100%; background: var(--background); color: var(--ink); }
  body { font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  button, input, select { font: inherit; color: inherit; }
  button:focus-visible, input:focus-visible, select:focus-visible, summary:focus-visible {
    outline: 2px solid var(--accent); outline-offset: 2px;
  }
  .app-shell { display: grid; grid-template-columns: 220px minmax(0, 1fr); min-height: 100vh; }
  .sidebar {
    position: sticky; top: 0; height: 100vh; padding: 28px 16px 20px;
    display: flex; flex-direction: column; gap: 30px;
    background: var(--surface); border-right: 1px solid var(--line);
  }
  .brand { display: flex; align-items: center; gap: 11px; padding: 0 10px; }
  .brand-mark {
    width: 34px; height: 34px; display: grid; place-items: center;
    border-radius: 9px; background: #263b5a; color: white;
    font-size: 13px; font-weight: 700; letter-spacing: -0.05em;
  }
  .brand-name { font-size: 15px; font-weight: 700; line-height: 1.2; }
  .brand-subtitle { color: var(--muted); font-size: 12px; }
  .nav-label { padding: 0 12px 7px; color: #98a2b3; font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; }
  nav.views { display: flex; flex-direction: column; gap: 3px; }
  nav.views button {
    width: 100%; padding: 10px 12px; border: 0; border-radius: 8px;
    background: transparent; color: #475467; text-align: left; cursor: pointer;
    font-weight: 550;
  }
  nav.views button:hover { background: var(--soft); color: var(--ink); }
  nav.views button[aria-current="true"] { background: var(--accent-soft); color: #254d91; font-weight: 700; }
  .sidebar-footer { margin-top: auto; padding: 0 12px; color: var(--muted); font-size: 12px; }
  .sidebar-footer strong { display: block; color: #475467; font-weight: 600; }
  .workspace { min-width: 0; }
  header.top, main { width: min(100%, 1500px); margin: 0 auto; padding-left: 36px; padding-right: 36px; }
  header.top { padding-top: 38px; padding-bottom: 24px; border-bottom: 1px solid var(--line); }
  .eyebrow { margin: 0 0 7px; color: var(--accent); font-size: 11px; font-weight: 750; letter-spacing: 0.1em; text-transform: uppercase; }
  h1 { margin: 0 0 6px; font-size: 30px; line-height: 1.2; font-weight: 700; letter-spacing: -0.035em; }
  .lede { max-width: 78ch; margin: 0; color: var(--muted); font-size: 14px; }
  .facts { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-top: 24px; }
  .fact { padding: 2px 0 2px 14px; border-left: 2px solid #d7e2f1; }
  .fact b { display: block; font-size: 21px; line-height: 1.2; font-weight: 700; font-variant-numeric: tabular-nums; }
  .fact span { display: block; color: var(--muted); font-size: 12px; }
  main { padding-top: 30px; padding-bottom: 64px; }
  .view { display: none; }
  .view.on { display: block; }
  h2 { margin: 0 0 7px; font-size: 23px; font-weight: 700; letter-spacing: -0.025em; line-height: 1.25; }
  h3 { margin: 0 0 12px; font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
  h4 { margin: 0; }
  p { margin: 0 0 14px; }
  p.note { max-width: 85ch; color: var(--muted); font-size: 14px; }
  .panel { min-width: 0; padding: 20px; border: 1px solid var(--line); border-radius: 12px; background: var(--surface); }
  .panel + .panel { margin-top: 16px; }
  .concerns-panel, .gaps-extra { margin-top: 16px; }
  .two { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; align-items: start; }
  .two > .panel + .panel { margin-top: 0; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }
  table { width: 100%; border-collapse: collapse; }
  th, td { padding: 10px 12px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }
  th { background: #f8fafc; color: var(--muted); font-size: 11px; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; }
  tr:last-child td { border-bottom: 0; }
  .table-wrap { overflow-x: auto; }
  .filters {
    display: flex; flex-wrap: wrap; align-items: end; gap: 12px;
    margin: 18px 0; padding: 16px; border: 1px solid var(--line);
    border-radius: 12px; background: var(--surface);
  }
  .filters label { display: flex; flex-direction: column; gap: 5px; color: #475467; font-size: 12px; font-weight: 600; }
  .filters select, .filters input:not([type="checkbox"]) {
    min-height: 36px; min-width: 170px; padding: 7px 10px;
    border: 1px solid #d0d5dd; border-radius: 7px; background: var(--surface); font-size: 13px;
  }
  .filters input#q { flex: 1 1 220px; }
  .filters .check-label { flex-direction: row; align-items: center; min-height: 36px; gap: 8px; white-space: nowrap; }
  .filters input[type="checkbox"] { width: 15px; height: 15px; margin: 0; accent-color: var(--accent); }
  #active-filter button { padding: 0 3px; border: 0; background: transparent; color: var(--accent); font-weight: 700; cursor: pointer; }
  .metric-summary { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; margin: 18px 0 14px; }
  .metric-summary span { padding: 12px 14px; border: 1px solid var(--line); border-radius: 10px; background: var(--surface); color: var(--muted); font-size: 12px; }
  .metric-summary b { display: block; color: var(--ink); font-size: 21px; line-height: 1.2; font-variant-numeric: tabular-nums; }
  .metric-legend { display: flex; flex-wrap: wrap; align-items: center; gap: 9px 18px; margin: 0 0 16px; color: var(--muted); font-size: 12px; }
  .metric-legend span { display: inline-flex; align-items: center; gap: 6px; }
  .legend-swatch { width: 10px; height: 10px; border-radius: 3px; border: 1px solid var(--line); background: var(--soft); }
  .legend-swatch.solved { background: var(--pass-bg); border-color: var(--pass-line); }
  .legend-swatch.failed { background: var(--fail-bg); border-color: var(--fail-line); }
  .legend-swatch.mixed { background: var(--mixed-bg); border-color: var(--mixed-line); }
  .metric-repo { margin: 0 0 16px; padding: 20px; border: 1px solid var(--line); border-radius: 12px; background: var(--surface); }
  .metric-repo h3 { display: flex; align-items: baseline; gap: 8px; margin: 0; font-size: 17px; }
  .metric-repo h3 small { color: var(--muted); font-size: 12px; font-weight: 500; }
  .metric-tier { margin: 18px 0 0; }
  .metric-tier h4 { margin: 0 0 9px; color: #475467; font-size: 12px; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; }
  .metric-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 9px; }
  .metric-tile {
    min-height: 130px; padding: 12px; display: flex; flex-direction: column; gap: 5px;
    border: 1px solid var(--line); border-radius: 9px; background: #f8fafc;
    text-align: left; cursor: pointer;
  }
  .metric-tile.solved { background: var(--pass-bg); border-color: var(--pass-line); }
  .metric-tile.failed { background: var(--fail-bg); border-color: var(--fail-line); }
  .metric-tile.mixed { background: var(--mixed-bg); border-color: var(--mixed-line); }
  .metric-tile:hover { border-color: var(--accent); box-shadow: 0 2px 10px rgba(24,34,48,0.08); }
  .tile-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 6px; color: var(--ink); font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  .tile-id { overflow-wrap: anywhere; font-size: 12px; line-height: 1.5; }
  .tile-number { flex: none; margin: -5px -5px 0 0; padding: 2px 6px; border: 1px solid var(--line); border-radius: 5px; background: var(--surface); color: var(--muted); font-size: 12px; font-weight: 700; }
  .tile-result { margin-top: auto; font-size: 12px; font-weight: 700; }
  .metric-tile.solved .tile-result { color: var(--pass); }
  .metric-tile.failed .tile-result { color: var(--fail); }
  .metric-tile.mixed .tile-result { color: var(--mixed); }
  .metric-tile.not-run .tile-result { color: var(--muted); }
  .tile-metrics { color: #475467; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; line-height: 1.35; }
  .task-dialog {
    width: min(1100px, calc(100vw - 32px)); height: min(92vh, 980px); max-height: calc(100vh - 24px); padding: 0;
    border: 1px solid var(--line); border-radius: 14px; background: var(--surface);
    box-shadow: 0 24px 70px rgba(16,24,40,0.22); overflow: auto;
  }
  .task-dialog::backdrop { background: rgba(16,24,40,0.45); }
  .dialog-close { float: right; padding: 5px 10px; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); cursor: pointer; }
  .detail { padding: 24px; }
  .detail h2 { font-size: 20px; }
  .task-description { margin: 20px 0; }
  .tags { display: flex; flex-wrap: wrap; gap: 6px; margin: 14px 0; }
  .tag { padding: 3px 7px; border: 1px solid var(--line); border-radius: 5px; background: var(--soft); color: #475467; font-size: 11px; }
  .excerpt { padding: 16px; white-space: pre-wrap; overflow-wrap: anywhere; border: 1px solid var(--line); border-radius: 8px; background: #fbfcfe; font-size: 14px; line-height: 1.6; }
  .complexity-box, .evaluation-box { padding-top: 17px; margin-top: 20px; border-top: 1px solid var(--line); }
  .dimension-table td:first-child { width: 32%; font-weight: 600; }
  .dimension-table td:nth-child(2) { width: 14%; text-align: center; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  .evaluation-summary { margin: 8px 0; font-size: 17px; }
  .token-detail { margin: 5px 0; color: var(--muted); }
  .status { display: inline-block; padding: 3px 8px; border-radius: 5px; background: var(--soft); font-size: 12px; font-weight: 700; }
  .status.solved { color: var(--pass); background: var(--pass-bg); }
  .status.failed { color: var(--fail); background: var(--fail-bg); }
  .status.mixed { color: var(--mixed); background: var(--mixed-bg); }
  .axis-grid { display: grid; grid-template-columns: 210px minmax(0, 1fr); gap: 16px; align-items: start; }
  .axis-list { display: flex; flex-direction: column; gap: 2px; padding: 8px; border: 1px solid var(--line); border-radius: 10px; background: var(--surface); }
  .axis-list button { padding: 9px 11px; border: 0; border-radius: 6px; background: transparent; text-align: left; cursor: pointer; color: #475467; font-size: 13px; }
  .axis-list button:hover { background: var(--soft); }
  .axis-list button[aria-current="true"] { background: var(--accent-soft); color: #254d91; font-weight: 700; }
  .axis-grid .panel h3:not(:first-child) { margin-top: 26px; }
  .bar-row { display: grid; grid-template-columns: minmax(120px, 190px) minmax(50px, 1fr) 34px; gap: 12px; align-items: center; margin: 8px 0; }
  .bar-row button { padding: 0; border: 0; background: transparent; text-align: left; cursor: pointer; font-size: 13px; }
  .bar-row button:hover { color: var(--accent); text-decoration: underline; }
  .track { height: 8px; overflow: hidden; border-radius: 10px; background: #edf1f6; }
  .fill { height: 100%; border-radius: 10px; background: #7398d1; }
  .matrix { overflow: auto; border: 1px solid var(--line); border-radius: 10px; background: var(--surface); }
  .matrix td, .matrix th { text-align: right; font-variant-numeric: tabular-nums; }
  .matrix td.label, .matrix th.label { text-align: left; white-space: nowrap; }
  .heat { display: inline-block; min-width: 2.3em; padding: 2px 6px; border-radius: 4px; text-align: center; }
  .callout { margin: 18px 0; padding: 15px 18px; border: 1px solid #d7e4f5; border-radius: 10px; background: #f1f6fd; color: #36547c; }
  .callout p:last-child { margin-bottom: 0; }
  @media (max-width: 1080px) {
    .app-shell { grid-template-columns: 1fr; }
    .sidebar { position: static; height: auto; padding: 14px 20px 0; gap: 12px; border-right: 0; border-bottom: 1px solid var(--line); }
    .sidebar .nav-label, .sidebar-footer { display: none; }
    .brand { padding: 0; }
    nav.views { flex-direction: row; gap: 4px; overflow-x: auto; white-space: nowrap; padding-bottom: 10px; }
    nav.views button { width: auto; }
  }
  @media (max-width: 720px) {
    header.top, main { padding-left: 18px; padding-right: 18px; }
    header.top { padding-top: 24px; }
    .facts { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
    .metric-summary { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .two, .axis-grid { grid-template-columns: 1fr; }
    .metric-repo, .panel { padding: 16px; }
    .metric-grid { grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); }
    .bar-row { grid-template-columns: minmax(100px, 145px) minmax(30px, 1fr) 28px; gap: 7px; }
    .filters label, .filters select, .filters input#q { flex: 1 1 100%; width: 100%; }
    .filters .check-label { width: auto; }
    .task-dialog { width: calc(100vw - 16px); height: calc(100vh - 16px); }
  }
</style>
</head>
<body>
<div class="app-shell">
  <aside class="sidebar">
    <div class="brand">
      <div class="brand-mark" aria-hidden="true">TA</div>
      <div><div class="brand-name">Task Atlas</div><div class="brand-subtitle">Benchmark workspace</div></div>
    </div>
    <div>
      <div class="nav-label">Explore</div>
      <nav class="views" aria-label="Sections">
        <button data-view="tasks" aria-current="true">Metrics</button>
        <button data-view="census">Overview</button>
        <button data-view="axes">Task categories</button>
        <button data-view="matrix">Compare categories</button>
        <button data-view="gaps">Data gaps</button>
      </nav>
    </div>
    <div class="sidebar-footer">Source<strong>data/tasks.jsonl</strong></div>
  </aside>
  <div class="workspace">
    <header class="top">
      <p class="eyebrow">Benchmark overview</p>
      <h1>Task Atlas</h1>
      <p class="lede">Explore task structure and model results across the public development set.</p>
      <div class="facts" id="facts"></div>
    </header>
    <main>
      <section class="view on" id="tasks"></section>
      <section class="view" id="census"></section>
      <section class="view" id="axes"></section>
      <section class="view" id="matrix"></section>
      <section class="view" id="gaps"></section>
    </main>
  </div>
</div>
<script id="atlas" type="application/json">__ATLAS__</script>
<script>
const ATLAS = JSON.parse(document.getElementById("atlas").textContent);
const TASKS = ATLAS.tasks;
const LABELS = ATLAS.labels;
const pretty = (axis, key) => {
  if (LABELS[axis] && LABELS[axis][key]) return LABELS[axis][key];
  return String(key).replaceAll("_", " ");
};
const countBy = (rows, field) => {
  const m = new Map();
  for (const row of rows) {
    const key = String(row[field]);
    m.set(key, (m.get(key) || 0) + 1);
  }
  return [...m.entries()].sort((a, b) => b[1] - a[1] || String(a[0]).localeCompare(String(b[0])));
};
const el = (html) => {
  const node = document.createElement("template");
  node.innerHTML = html.trim();
  return node.content.firstChild;
};
const bars = (pairs, field, max) => pairs.map(([key, n]) => `
  <div class="bar-row">
    <button data-jump="${field}:${key}">${pretty(field, key)}</button>
    <div class="track"><div class="fill" style="width:${Math.max(2, 100 * n / max)}%"></div></div>
    <span class="mono">${n}</span>
  </div>`).join("");

function show(id) {
  document.querySelectorAll("nav.views button").forEach(b => {
    if (b.dataset.view === id) b.setAttribute("aria-current", "true");
    else b.removeAttribute("aria-current");
  });
  document.querySelectorAll("main .view").forEach(v => v.classList.toggle("on", v.id === id));
}
document.querySelectorAll("nav.views button").forEach(b => b.addEventListener("click", () => show(b.dataset.view)));

const evalSummary = ATLAS.summary.eval;
document.getElementById("facts").innerHTML = [
  [TASKS.length, "public tasks"],
  [TASKS.filter(t => t.focused).length, "held out comparison tasks"],
  [evalSummary.strict_calibrated, "validated reference patches"],
  [evalSummary.tasks_with_a_finished_strict_run, "tasks with any result"],
].map(([n, s]) => `<div class="fact"><b>${n}</b><span>${s}</span></div>`).join("");

const censusAxes = ["repo", "language", "intent", "statement", "size", "locality", "localization", "complexity_tier"];
document.getElementById("census").innerHTML = `
  <h2>Dataset overview</h2>
  <p class="note">Four repositories, but not four equal problems. Most of the mass is recent FastAPI work: dependency injection, OpenAPI, and typing. Rich is a second cluster around terminal text. Requests is a thin slice. HTTPX is one task.</p>
  <div class="two">
    ${censusAxes.map(field => {
      const pairs = countBy(TASKS, field);
      const max = pairs[0][1];
      return `<section class="panel"><h3>${ATLAS.axes.find(a => a.field === field).title}</h3>${bars(pairs, field, max)}</section>`;
    }).join("")}
  </div>
  <section class="panel concerns-panel">
    <h3>Technical concerns, multi-label</h3>
    <p class="note">A task can carry several. These come from the reference diff and the title, so they describe the edit, not only the words in the issue.</p>
    ${bars(ATLAS.summary.concerns.map(d => [d.key, d.n]), "concerns", ATLAS.summary.concerns[0].n)}
  </section>
`;

let currentAxis = "subsystem";
function drawAxes() {
  const axis = ATLAS.axes.find(a => a.field === currentAxis);
  const pairs = countBy(TASKS, currentAxis);
  const max = pairs[0][1];
  document.getElementById("axes").innerHTML = `
    <h2>Explore task categories</h2>
    <p class="note">Select a dimension to see how its tasks are distributed.</p>
    <div class="axis-grid">
      <div class="axis-list">
        ${ATLAS.axes.map(a => `<button data-axis="${a.field}" aria-current="${a.field === currentAxis}">${a.title}</button>`).join("")}
      </div>
      <section class="panel">
        <h3>${axis.title}</h3>
        <p class="note">${axis.note}</p>
        ${bars(pairs, currentAxis, max)}
        <h3>Tasks in the largest bucket</h3>
        <div id="axis-tasks"></div>
      </section>
    </div>`;
  document.querySelectorAll("[data-axis]").forEach(b => b.addEventListener("click", () => {
    currentAxis = b.dataset.axis; drawAxes();
  }));
  const top = pairs[0][0];
  fillTaskTable(document.getElementById("axis-tasks"), TASKS.filter(t => String(t[currentAxis]) === top).slice(0, 12));
}
drawAxes();

let matrixX = "repo";
let matrixY = "intent";
function drawMatrix() {
  const fields = ATLAS.axes.map(a => a.field);
  const xs = countBy(TASKS, matrixX).map(d => d[0]);
  const ys = countBy(TASKS, matrixY).map(d => d[0]);
  let peak = 1;
  const cell = (y, x) => TASKS.filter(t => String(t[matrixY]) === y && String(t[matrixX]) === x).length;
  for (const y of ys) for (const x of xs) peak = Math.max(peak, cell(y, x));
  document.getElementById("matrix").innerHTML = `
    <h2>Compare categories</h2>
    <p class="note">Task counts across two categories. Darker blue cells contain more tasks.</p>
    <div class="filters">
      <label>Rows <select id="my">${fields.map(f => `<option value="${f}" ${f === matrixY ? "selected" : ""}>${pretty("axis", ATLAS.axes.find(a => a.field === f).title)}</option>`).join("")}</select></label>
      <label>Columns <select id="mx">${fields.map(f => `<option value="${f}" ${f === matrixX ? "selected" : ""}>${ATLAS.axes.find(a => a.field === f).title}</option>`).join("")}</select></label>
    </div>
    <div class="matrix"><table>
      <thead><tr><th class="label">${pretty("axis", ATLAS.axes.find(a => a.field === matrixY).title)}</th>${xs.map(x => `<th>${pretty(matrixX, x)}</th>`).join("")}<th>All</th></tr></thead>
      <tbody>
        ${ys.map(y => `<tr><td class="label">${pretty(matrixY, y)}</td>${xs.map(x => {
          const n = cell(y, x);
          const alpha = n ? (0.08 + 0.22 * n / peak) : 0;
          return `<td><span class="heat" style="background:rgba(49,94,168,${alpha})">${n || ""}</span></td>`;
        }).join("")}<td class="mono">${TASKS.filter(t => String(t[matrixY]) === y).length}</td></tr>`).join("")}
      </tbody>
    </table></div>`;
  document.getElementById("my").addEventListener("change", e => { matrixY = e.target.value; drawMatrix(); });
  document.getElementById("mx").addEventListener("change", e => { matrixX = e.target.value; drawMatrix(); });
}
drawMatrix();

const evaluationSelectors = ATLAS.evaluation_selectors;
const availableLanguages = countBy(TASKS, "language").map(([language]) => language);
let selectedModel = evaluationSelectors.default_model;
let selectedHarness = evaluationSelectors.default_harness;
let taskScope = "all";
let onlyEvaluated = false;
const filterState = Object.fromEntries(ATLAS.axes.map(axis => [axis.field, ""]));
filterState.language = availableLanguages.length === 1 ? availableLanguages[0] : "";
filterState.concerns = "";
filterState.q = "";
function selectedEvaluation(task) {
  const runs = task.eval_runs.filter(run => run.model === selectedModel && run.harness === selectedHarness);
  if (!runs.length) return null;
  const sumKnown = field => {
    const values = runs.map(run => run[field]).filter(Number.isFinite);
    return values.length ? values.reduce((sum, value) => sum + value, 0) : null;
  };
  const resolved = runs.filter(run => run.resolved).length;
  const contextRuns = runs.filter(run => Number.isFinite(run.peak_context_fraction));
  const peakRun = contextRuns.length
    ? contextRuns.reduce((peak, run) => run.peak_context_fraction > peak.peak_context_fraction ? run : peak)
    : null;
  return {
    attempts: runs.length,
    resolved,
    status: runs.length === 1 ? runs[0].status : null,
    rate: Math.round(100 * resolved / runs.length),
    elapsed_seconds: sumKnown("elapsed_seconds"),
    peak_context_fraction: peakRun ? peakRun.peak_context_fraction : null,
    peak_prompt_tokens: peakRun ? peakRun.peak_prompt_tokens : null,
    context_window: peakRun ? peakRun.context_window : null,
    prompt_tokens: sumKnown("prompt_tokens"),
    completion_tokens: sumKnown("completion_tokens"),
  };
}
function formatDuration(seconds) {
  if (seconds === null) return "";
  if (seconds < 60) return `${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m ${seconds % 60}s`;
  return `${Math.floor(minutes / 60)}h ${minutes % 60}m`;
}
function formatContext(fraction) {
  if (fraction === null) return "";
  const percent = fraction * 100;
  return `${percent < 10 ? percent.toFixed(1) : Math.round(percent)}%`;
}
function formatTokens(value) {
  return value === null ? "" : new Intl.NumberFormat().format(value);
}
function compactTokens(value) {
  if (value === null) return "";
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`;
  if (value >= 10_000) return `${Math.round(value / 1_000)}k`;
  if (value >= 1_000) return `${(value / 1_000).toFixed(1)}k`;
  return String(value);
}
function taskRows() {
  return TASKS.filter(t => {
    if (taskScope === "focused" && !t.focused) return false;
    for (const [field, value] of Object.entries(filterState)) {
      if (!value || field === "q") continue;
      if (field === "concerns" ? !t.concerns.includes(value) : String(t[field]) !== value) return false;
    }
    if (onlyEvaluated && !selectedEvaluation(t)) return false;
    if (filterState.q) {
      const query = filterState.q.trim().toLowerCase();
      if (/^#\d+$/.test(query)) {
        if (t.atlas_index !== Number(query.slice(1))) return false;
      } else {
        const blob = `${t.instance_id} ${t.title} ${t.paths.join(" ")} ${t.concerns.join(" ")}`.toLowerCase();
        if (!blob.includes(query)) return false;
      }
    }
    return true;
  });
}
function resultState(result) {
  if (!result) return "not-run";
  if (result.resolved === 0) return "failed";
  if (result.resolved === result.attempts) return "solved";
  return "mixed";
}
function resultLabel(result) {
  if (!result) return "Not evaluated";
  if (result.attempts === 1) return result.status === "timeout" ? "Timed out" : result.resolved ? "Passed" : "Failed";
  return `${result.resolved}/${result.attempts} passed`;
}
function drawTasks() {
  const selectorOptions = (values, selected) => values.map(value =>
    `<option value="${escapeHtml(value)}" ${value === selected ? "selected" : ""}>${escapeHtml(value)}</option>`
  ).join("");
  document.getElementById("tasks").innerHTML = `
    <h2>Metrics</h2>
    <p class="note">${availableLanguages.length === 1 ? `All ${TASKS.length} tasks are ${escapeHtml(availableLanguages[0])}.` : `${TASKS.length} tasks across ${availableLanguages.length} languages.`} Select a model and harness to see available results, or choose the fixed evaluation set. Peak context is the largest prompt's share of the available context window.</p>
    <div class="filters">
      <label>Task set <select id="task-set"><option value="all" ${taskScope === "all" ? "selected" : ""}>All tasks (${TASKS.length})</option><option value="focused" ${taskScope === "focused" ? "selected" : ""}>Evaluation set (${TASKS.filter(t => t.focused).length})</option></select></label>
      <label>Language <select id="language-filter"><option value="" ${!filterState.language ? "selected" : ""}>All languages</option>${selectorOptions(availableLanguages, filterState.language)}</select></label>
      <label>Model <select id="model-filter">${selectorOptions(evaluationSelectors.models, selectedModel)}</select></label>
      <label>Harness <select id="harness-filter">${selectorOptions(evaluationSelectors.harnesses, selectedHarness)}</select></label>
      <input id="q" aria-label="Search tasks" placeholder="Search #, task ID, or title">
      <label class="check-label"><input id="evaluated-only" type="checkbox" ${onlyEvaluated ? "checked" : ""}> Evaluated only</label>
    </div>
    <div id="active-filter"></div>
    <div id="metric-summary" class="metric-summary"></div>
    <div class="metric-legend">
      <span><i class="legend-swatch solved"></i> Passed</span>
      <span><i class="legend-swatch failed"></i> Failed</span>
      <span><i class="legend-swatch mixed"></i> Mixed attempts</span>
      <span><i class="legend-swatch not-run"></i> Not evaluated</span>
      <span>In / Out = tokens used</span>
    </div>
    <div id="task-board"></div>
    <dialog id="task-dialog" class="task-dialog"><div id="task-detail"></div></dialog>`;
  document.getElementById("q").value = filterState.q;
  document.getElementById("q").addEventListener("input", e => { filterState.q = e.target.value; paintTasks(); });
  document.getElementById("task-set").addEventListener("change", e => { taskScope = e.target.value; paintTasks(); });
  document.getElementById("language-filter").addEventListener("change", e => { filterState.language = e.target.value; paintTasks(); });
  document.getElementById("model-filter").addEventListener("change", e => { selectedModel = e.target.value; paintTasks(); });
  document.getElementById("harness-filter").addEventListener("change", e => { selectedHarness = e.target.value; paintTasks(); });
  document.getElementById("evaluated-only").addEventListener("change", e => { onlyEvaluated = e.target.checked; paintTasks(); });
  document.getElementById("task-board").addEventListener("click", e => {
    const tile = e.target.closest(".metric-tile");
    if (tile) openTask(TASKS.find(task => task.instance_id === tile.dataset.id));
  });
  const dialog = document.getElementById("task-dialog");
  dialog.addEventListener("click", e => {
    const bounds = dialog.getBoundingClientRect();
    if (e.clientX < bounds.left || e.clientX > bounds.right || e.clientY < bounds.top || e.clientY > bounds.bottom) dialog.close();
  });
  paintTasks();
}
function metricTile(task) {
  const result = selectedEvaluation(task);
  const state = resultState(result);
  const usage = result ? [
    result.elapsed_seconds === null ? "" : `Time ${formatDuration(result.elapsed_seconds)}`,
    result.peak_context_fraction === null ? "" : `Peak context ${formatContext(result.peak_context_fraction)}`,
  ].filter(Boolean).join(" · ") : "";
  const tokens = result ? [
    result.prompt_tokens === null ? "" : `In ${compactTokens(result.prompt_tokens)}`,
    result.completion_tokens === null ? "" : `Out ${compactTokens(result.completion_tokens)}`,
  ].filter(Boolean).join(" · ") : "";
  return `<button class="metric-tile ${state}" data-id="${escapeHtml(task.instance_id)}">
    <span class="tile-head"><span class="tile-id">${escapeHtml(task.instance_id)}</span><strong class="tile-number">#${task.atlas_index}</strong></span>
    <span class="tile-result">${resultLabel(result)}</span>
    ${usage ? `<span class="tile-metrics">${usage}</span>` : ""}
    ${tokens ? `<span class="tile-metrics">${tokens}</span>` : ""}
  </button>`;
}
function paintTasks() {
  const rows = taskRows();
  const counts = { solved: 0, failed: 0, mixed: 0, "not-run": 0 };
  rows.forEach(task => { counts[resultState(selectedEvaluation(task))]++; });
  document.getElementById("metric-summary").innerHTML = `
    <span><b>${rows.length}</b> tasks shown</span>
    <span><b>${counts.solved}</b> passed</span>
    <span><b>${counts.failed}</b> failed</span>
    <span><b>${counts.mixed}</b> mixed</span>
    <span><b>${counts["not-run"]}</b> not evaluated</span>`;
  const active = Object.entries(filterState).find(([field, value]) => field !== "q" && value);
  document.getElementById("active-filter").innerHTML = active
    ? `<p class="note">Category: ${escapeHtml(pretty(active[0], active[1]))} <button id="clear-metric-filter">Clear</button></p>`
    : "";
  const clear = document.getElementById("clear-metric-filter");
  if (clear) clear.addEventListener("click", () => {
    Object.keys(filterState).forEach(field => { if (field !== "q") filterState[field] = ""; });
    paintTasks();
  });
  const tiers = ["easy", "medium", "hard", "complex"];
  const repoLabels = { fastapi: "FastAPI", rich: "Rich", requests: "Requests", httpx: "HTTPX" };
  const repos = countBy(TASKS, "repo").map(([repo]) => repo);
  document.getElementById("task-board").innerHTML = rows.length ? repos.map(repo => {
    const repoRows = rows.filter(task => task.repo === repo);
    if (!repoRows.length) return "";
    const groups = tiers.map(tier => {
      const tasks = repoRows.filter(task => task.complexity_tier === tier)
        .sort((a, b) => a.atlas_index - b.atlas_index);
      if (!tasks.length) return "";
      return `<section class="metric-tier">
        <h4>${pretty("complexity_tier", tier)} · ${tasks.length} tasks</h4>
        <div class="metric-grid">${tasks.map(metricTile).join("")}</div>
      </section>`;
    }).join("");
    return `<section class="metric-repo">
      <h3>${escapeHtml(repoLabels[repo] || repo)} <small>${repoRows.length} tasks</small></h3>
      ${groups}
    </section>`;
  }).join("") : '<p class="note">No tasks match this selection.</p>';
}
function openTask(task) {
  if (!task) return;
  const host = document.getElementById("task-detail");
  host.innerHTML = `
    <div class="detail">
      <button class="dialog-close" id="close-task" aria-label="Close task details">Close</button>
      <div class="mono">Task #${task.atlas_index} · ${escapeHtml(task.instance_id)}</div>
      <h2>${escapeHtml(task.title)}</h2>
      <div class="tags">
        <span class="tag">${escapeHtml(task.repo)}</span>
        <span class="tag">${escapeHtml(task.language)}</span>
        <span class="tag">${pretty("intent", task.intent)}</span>
        <span class="tag">${pretty("subsystem", task.subsystem)}</span>
        <span class="tag">${task.size}</span>
        <span class="tag">${pretty("locality", task.locality)}</span>
        <span class="tag">${pretty("statement", task.statement)}</span>
        <span class="tag">${pretty("complexity_tier", task.complexity.tier)}</span>
        ${task.also_subsystems.map(name => `<span class="tag">Also: ${pretty("subsystem", name)}</span>`).join("")}
        ${task.focused ? `<span class="tag">focused set</span>` : ""}
      </div>
      ${evaluationDetail(task)}
      <section class="task-description">
        <h3>Task description</h3>
        <div class="excerpt">${escapeHtml(task.problem_statement)}</div>
      </section>
      <p class="note">${task.changed_lines} changed lines (${task.added} added, ${task.deleted} deleted) across ${task.files} file${task.files === 1 ? "" : "s"}, ${task.hunks} hunks. Tests add ${task.tests.test_functions} functions in ${task.tests.files} file${task.tests.files === 1 ? "" : "s"}${task.tests.parametrized ? ", parametrized" : ""}.</p>
      <p class="mono">${task.paths.map(escapeHtml).join("<br>")}</p>
      <p class="note">Intent: ${escapeHtml(task.intent_why)}. Issue shape: ${escapeHtml(task.statement_why)}. Localization cue: ${pretty("localization", task.localization)}. ${task.strict_calibration ? "Reference patch passes strict calibration." : task.calibration_resolved ? "Reference patch passes only with excluded tests." : "No strict calibration pass on record."}</p>
      <div class="tags">${task.concerns.map(c => `<span class="tag">${escapeHtml(c)}</span>`).join("")}</div>
      <div class="complexity-box">
        <h3>Structural complexity · ${task.complexity.score}/${task.complexity.max_score}</h3>
        <p class="note">Five dimensions, each scored from 0 to 2 using the issue, reference change, and tests.</p>
        <table class="dimension-table"><thead><tr><th>Dimension</th><th>Score</th><th>Evidence</th></tr></thead><tbody>
          ${task.complexity.dimensions.map(d => `<tr><td>${escapeHtml(d.label)}</td><td>${d.score}/2</td><td>${escapeHtml(d.evidence)}</td></tr>`).join("")}
        </tbody></table>
      </div>
    </div>`;
  const dialog = document.getElementById("task-dialog");
  document.getElementById("close-task").addEventListener("click", () => dialog.close());
  dialog.showModal();
}
function evaluationDetail(task) {
  const result = selectedEvaluation(task);
  if (!result) return "";
  const tokenTotal = result.prompt_tokens === null && result.completion_tokens === null
    ? null
    : (result.prompt_tokens || 0) + (result.completion_tokens || 0);
  const tokenDetails = [
    result.prompt_tokens === null ? "" : `Input ${formatTokens(result.prompt_tokens)}`,
    result.completion_tokens === null ? "" : `Output ${formatTokens(result.completion_tokens)}`,
    tokenTotal === null ? "" : `Total ${formatTokens(tokenTotal)}`,
  ].filter(Boolean);
  const contextTokens = result.peak_prompt_tokens !== null && result.context_window !== null
    ? ` (${formatTokens(result.peak_prompt_tokens)} / ${formatTokens(result.context_window)} tokens)` : "";
  return `<div class="evaluation-box">
    <h3>Selected evaluation</h3>
    <p class="note">${escapeHtml(selectedModel)} · ${escapeHtml(selectedHarness)}</p>
    <p class="evaluation-summary"><span class="status ${resultState(result)}">${resultLabel(result)}</span> · ${result.rate}% solve rate</p>
    ${result.elapsed_seconds === null ? "" : `<p class="token-detail">Time ${formatDuration(result.elapsed_seconds)}</p>`}
    ${result.peak_context_fraction === null ? "" : `<p class="token-detail">Peak context ${formatContext(result.peak_context_fraction)}${contextTokens}</p>`}
    ${tokenDetails.length ? `<p class="token-detail">${tokenDetails.join(" · ")} tokens</p>` : ""}
  </div>`;
}
function fillTaskTable(host, rows) {
  host.innerHTML = `<table><thead><tr><th>Task</th><th>Intent</th><th>Subsystem</th><th>Lines</th></tr></thead><tbody>
    ${rows.map(task => `<tr><td><div class="mono">${task.instance_id}</div>${escapeHtml(task.title.slice(0, 72))}</td><td>${pretty("intent", task.intent)}</td><td>${pretty("subsystem", task.subsystem)}</td><td class="mono">${task.changed_lines}</td></tr>`).join("")}
  </tbody></table>`;
}
function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
}

function drawGaps() {
  const cells = ATLAS.summary.cells;
  const thin = cells.filter(c => c.n <= 2);
  const thick = cells.filter(c => c.n >= 6);
  const titleOnly = TASKS.filter(t => t.statement === "title_only");
  const byRepoShape = {};
  for (const t of TASKS) {
    const k = t.repo + "|" + t.statement;
    byRepoShape[k] = (byRepoShape[k] || 0) + 1;
  }
  document.getElementById("gaps").innerHTML = `
    <h2>Where a synthetic set should spend its budget</h2>
    <div class="callout">
      <p>Do not generate a trace for every combination. The public set already concentrates in a few FastAPI skills. A useful synthetic set copies the distinctions below and fills the thin cells that are real skills, instead of cloning the thick cells again.</p>
    </div>
    <div class="two">
      <section class="panel">
        <h3>Thick cells, already measurable</h3>
        <p class="note">Six or more tasks share a repository, subsystem, and intent. These are the slices an evaluation can already speak about. More copies of these teach less.</p>
        <div class="table-wrap"><table><thead><tr><th>Repo</th><th>Subsystem</th><th>Intent</th><th>n</th></tr></thead><tbody>
          ${thick.map(c => `<tr><td>${c.repo}</td><td>${pretty("subsystem", c.subsystem)}</td><td>${pretty("intent", c.intent)}</td><td class="mono">${c.n}</td></tr>`).join("")}
        </tbody></table></div>
      </section>
      <section class="panel">
        <h3>Thin cells, distinct skills</h3>
        <p class="note">One or two tasks. Worth a targeted generator when the subsystem is a real part of the agent’s job. Skip cells that are accidents of one unusual patch.</p>
        <div class="table-wrap"><table><thead><tr><th>Repo</th><th>Subsystem</th><th>Intent</th><th>n</th></tr></thead><tbody>
          ${thin.map(c => `<tr><td>${c.repo}</td><td>${pretty("subsystem", c.subsystem)}</td><td>${pretty("intent", c.intent)}</td><td class="mono">${c.n}</td></tr>`).join("")}
        </tbody></table></div>
      </section>
    </div>
    <section class="panel gaps-extra">
      <h3>Issue shape is its own generation target</h3>
      <p class="note">${titleOnly.length} tasks are a title and almost nothing else. A model can look strong on PR writeups that name the file and still fail when the prompt is a one-line bug report. Generate both shapes inside the same subsystem.</p>
      <div class="table-wrap"><table><thead><tr><th>Repository</th><th>Title only</th><th>Short prose</th><th>Repro</th><th>PR writeup</th><th>PR with repro</th></tr></thead><tbody>
        ${[...new Set(TASKS.map(t => t.repo))].map(repo => `<tr><td>${repo}</td>${["title_only","short_prose","repro","pr_writeup","pr_with_repro"].map(shape => `<td class="mono">${byRepoShape[repo + "|" + shape] || 0}</td>`).join("")}</tr>`).join("")}
      </tbody></table></div>
    </section>
    <section class="panel gaps-extra">
      <h3>Hold out the focused 48</h3>
      <p class="note">Those instance IDs chose the harness and teacher. Training or synthetic data used to make that choice should use the other ${TASKS.length - TASKS.filter(t => t.focused).length} tasks, or new tasks generated in the same categories.</p>
    </section>
  `;
}

drawTasks();
drawGaps();

document.body.addEventListener("click", e => {
  const jump = e.target.closest("[data-jump]");
  if (!jump) return;
  const [field, key] = jump.dataset.jump.split(":");
  if (filterState[field] !== undefined) {
    Object.keys(filterState).forEach(k => { if (k !== "q") filterState[k] = ""; });
    filterState[field] = key;
    taskScope = "all";
    show("tasks");
    drawTasks();
  }
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
