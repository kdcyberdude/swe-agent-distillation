"""Build a comparative report from the cached 3,225-row analysis table."""

from __future__ import annotations

import csv
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from analyze import HARNESSES, MODELS, RESULTS
from run_one import ROOT


def number(row: dict, field: str) -> float | None:
    value = row.get(field)
    return float(value) if value not in (None, "") else None


def median(values: list[float]) -> str:
    return f"{statistics.median(values):,.0f}" if values else "—"


def p90(values: list[float]) -> str:
    return f"{sorted(values)[math.ceil(len(values) * .9) - 1]:,.0f}" if values else "—"


def clean(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")[:180]


def main() -> None:
    with (RESULTS / "analysis.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    expected = 129 * len(MODELS) * len(HARNESSES)
    if len(rows) != expected:
        raise RuntimeError(f"Expected {expected} analysis rows, found {len(rows)}")
    groups = defaultdict(list)
    by_task = defaultdict(dict)
    for row in rows:
        groups[row["model"], row["harness"]].append(row)
        by_task[row["model"], row["instance_id"]][row["harness"]] = row
    complete = sum(row["status"] == "complete" for row in rows)
    title = "Complete local agent analysis" if complete == expected else "Partial local agent analysis"
    lines = [f"# {title}", "", f"Generated: {datetime.now(timezone.utc).isoformat()}.",
             f"Completed results: {complete:,} / {expected:,}.", "",
             "The comparison below uses the 124 tasks whose reference patches pass without environment exclusions. The five excluded-environment tasks and every per-task outcome remain in analysis.md and analysis.csv. Input tokens are cumulative across model calls and include repeated context. A peak context value describes one call. Missing reasoning or cache counters are unknown, not zero.", "",
             "## Coverage across harnesses", "",
             "A task enters this table only after all five harnesses finish for that model. Union solved counts tasks resolved by at least one harness; best single is the most any one harness solved on the same common task set.", "",
             "| Model | Common strict tasks | Union solved | Best single | Added by combining harnesses |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for model in MODELS:
        common = [entries for (name, _), entries in by_task.items() if name == model
                  and len(entries) == len(HARNESSES)
                  and all(row["status"] == "complete" and row["reference_patch_passes_strict"] == "True"
                          for row in entries.values())]
        union = sum(any(row["resolved"] == "True" for row in entries.values()) for entries in common)
        best = max((sum(entries[h]["resolved"] == "True" for entries in common) for h in HARNESSES), default=0)
        lines.append(f"| {model} | {len(common)}/124 | {union} | {best} | {union - best} |")
    lines += ["", "## Token, context, and time use", "",
              "The token totals are for completed strict tasks only. Success and failure medians show output tokens per run; the peak context column is the 90th percentile percentage of the configured context window. Length hits count completed replies that reached their output ceiling when reported.", "",
              "| Model | Harness | Strict tasks | Input total | Output total | Output median solved | Output median failed | Peak context p90 | Calls above half context | Length hits | Minutes p90 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for model in MODELS:
        for harness in HARNESSES:
            group = [row for row in groups[model, harness]
                     if row["status"] == "complete" and row["reference_patch_passes_strict"] == "True"]
            inputs = [number(row, "prompt_tokens") for row in group]
            outputs = [number(row, "completion_tokens") for row in group]
            solved = [number(row, "completion_tokens") for row in group if row["resolved"] == "True"]
            failed = [number(row, "completion_tokens") for row in group if row["resolved"] != "True"]
            contexts = [100 * number(row, "peak_context_fraction") for row in group
                        if number(row, "peak_context_fraction") is not None]
            length_hits = sum(number(row, "length_limited_calls") or 0 for row in group)
            minutes = [number(row, "elapsed_seconds") / 60 for row in group
                       if number(row, "elapsed_seconds") is not None]
            lines.append(
                f"| {model} | {harness} | {len(group)}/124 | "
                f"{sum(v for v in inputs if v is not None):,.0f} | "
                f"{sum(v for v in outputs if v is not None):,.0f} | "
                f"{median([v for v in solved if v is not None])} | "
                f"{median([v for v in failed if v is not None])} | "
                f"{p90(contexts) + '%' if contexts else '—'} | {sum(v > 50 for v in contexts)} | "
                f"{length_hits:,.0f} | {p90(minutes)} |"
            )
    lines += ["", "## Paired harness outcomes", "",
              "Each row compares the same strict tasks that both harnesses completed. A-only and B-only are resolved by just that harness; both and neither cover the rest. Partial rows should not be used to rank harnesses.", "",
              "| Model | A | B | Common tasks | A only | B only | Both | Neither |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for model in MODELS:
        for index, a in enumerate(HARNESSES):
            for b in HARNESSES[index + 1:]:
                pairs = [(entries[a], entries[b]) for (name, _), entries in by_task.items()
                         if name == model and a in entries and b in entries
                         and entries[a]["status"] == entries[b]["status"] == "complete"
                         and entries[a]["reference_patch_passes_strict"] == "True"]
                a_only = sum(x["resolved"] == "True" and y["resolved"] != "True" for x, y in pairs)
                b_only = sum(y["resolved"] == "True" and x["resolved"] != "True" for x, y in pairs)
                both = sum(x["resolved"] == y["resolved"] == "True" for x, y in pairs)
                lines.append(f"| {model} | {a} | {b} | {len(pairs)}/124 | {a_only} | {b_only} | {both} | {len(pairs) - a_only - b_only - both} |")
    lines += ["", "## Outcomes by repository", "",
              "Only completed strict tasks enter each denominator.", "",
              "| Model | Harness | Repository | Resolved | Completed |",
              "| --- | --- | --- | ---: | ---: |"]
    repos = sorted({row["repo"] for row in rows})
    for model in MODELS:
        for harness in HARNESSES:
            for repo in repos:
                group = [row for row in groups[model, harness]
                         if row["repo"] == repo and row["status"] == "complete"
                         and row["reference_patch_passes_strict"] == "True"]
                lines.append(f"| {model} | {harness} | {repo} | {sum(row['resolved'] == 'True' for row in group)} | {len(group)} |")
    lines += ["", "## Frequent failure signatures", "",
              "These are observed local grader or agent outcomes, not necessarily the root cause. Inspect each saved patch and trajectory before attributing a failure to the model or harness.", "",
              "| Model | Harness | Most frequent non-success reasons |",
              "| --- | --- | --- |"]
    for model in MODELS:
        for harness in HARNESSES:
            reasons = Counter(row["failure_reason"] for row in groups[model, harness]
                              if row["status"] == "complete" and row["resolved"] != "True")
            summary = "; ".join(f"{clean(reason)} ({count})" for reason, count in reasons.most_common(3)) or "—"
            lines.append(f"| {model} | {harness} | {summary} |")
    lines += ["", "## Case notes and limitations", "",
              "Calibration uses the provided reference fix; the grader applies the test patch withheld from the agents, with five documented environment exclusions. The Kaggle hidden test set and official evaluator may produce different outcomes. These runs use locally hosted models and no model-provider API keys. The active GPU groups, requested contexts, harness versions, and any intervention are recorded in server_config.json and each result.json. Raw trajectories, patches, workspaces, and model weights remain in the local ignored results and models directories; the repository snapshot contains the analysis tables.", ""]
    observations = RESULTS / "observations.md"
    if observations.exists():
        lines += ["Selected case notes from saved traces:", ""]
        lines += observations.read_text().splitlines()[4:]
    lines += ["", "The accompanying analysis.md contains the 129-task outcome table, and analysis.csv contains one row for every model, harness, and task combination.", ""]
    output = RESULTS / "final_report.md"
    output.write_text("\n".join(lines))
    print(output)


if __name__ == "__main__":
    main()
