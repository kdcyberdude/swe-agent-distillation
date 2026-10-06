"""Read-only evidence triage for completed ReSum 48-task summary32k episodes.

Flags shell results for manual summary-fidelity review. A flag is evidence to
inspect, not a semantic verdict about an accepted summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


DEFAULT_EXPERIMENT = Path(__file__).resolve().parents[1] / "results/resum/resum-48-v1"
RETURNCODE = re.compile(r"^\s*<returncode>(-?\d+)</returncode>")
DIAGNOSTIC = re.compile(
    r"(?im)^.*(?:bash:|sh:|warning:|SyntaxError:|IndentationError:|"
    r"Traceback \(most recent call last\):|command not found).*$"
)


def compact(value: str, limit: int = 220) -> str:
    value = " ".join(value.split())
    return value[:limit] + ("…" if len(value) > limit else "")


def calls(messages: list[dict]) -> list[dict]:
    """Pair bash calls/results by tool ID, retaining trajectory indices."""
    pending = {}
    actions = []
    for index, message in enumerate(messages):
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                if function.get("name") != "bash":
                    continue
                try:
                    arguments = function.get("arguments")
                    args = json.loads(arguments) if isinstance(arguments, str) else arguments
                    command = args.get("command")
                except (AttributeError, ValueError, TypeError):
                    continue
                if isinstance(command, str) and call.get("id"):
                    pending[call["id"]] = (index, command)
        elif message.get("role") == "tool":
            pair = pending.pop(message.get("tool_call_id"), None)
            if pair is None:
                continue
            content = str(message.get("content") or "")
            match = RETURNCODE.match(content)
            if not match:
                continue
            command_index, command = pair
            actions.append({"command_index": command_index, "result_index": index,
                            "command_head": compact(command.splitlines()[0] if command else ""),
                            "command_sha256": hashlib.sha256(command.encode()).hexdigest(),
                            "exit_code": int(match.group(1)), "result": content})
    return actions


def inspect_episode(directory: Path, task_number: int | None, follow: int) -> dict:
    trajectory = json.loads((directory / "trajectory.json").read_text())
    messages = trajectory["messages"]
    actions = calls(messages)
    events_path = directory / "context_events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()
              if line.strip()] if events_path.is_file() else []
    accepted = [event for event in events if event.get("event") == "compaction"]
    compactions = []
    previous_end = 0
    for event in accepted:
        end = event.get("source_end")
        if type(end) is not int or not previous_end <= end <= len(messages):
            raise ValueError(f"Invalid source_end {end!r} in {directory}")
        interval = [action for action in actions if previous_end <= action["result_index"] < end]
        findings = []
        for action in interval:
            diagnostic = DIAGNOSTIC.search(action["result"])
            if action["exit_code"] == 0 and diagnostic is None:
                continue
            following = [later for later in actions if later["result_index"] > action["result_index"]][:follow]
            findings.append({
                "command_index": action["command_index"],
                "result_index": action["result_index"],
                "command_head": action["command_head"],
                "command_sha256": action["command_sha256"],
                "exit_code": action["exit_code"],
                "diagnostic": compact(diagnostic.group(0)) if diagnostic else None,
                "result_excerpt": compact(action["result"], 350),
                "following_actions": [{**{key: later[key] for key in
                                         ("command_index", "result_index", "command_head", "exit_code")},
                                       "after_source_end": later["result_index"] >= end}
                                      for later in following],
            })
        summary = event.get("summary") or ""
        compactions.append({"source_start": previous_end, "source_end": end,
                            "summary_sha256": hashlib.sha256(summary.encode()).hexdigest(),
                            "summary_excerpt": compact(summary, 1200),
                            "findings": findings})
        previous_end = end
    return {"task_id": directory.parent.name, "task_number": task_number,
            "seed": directory.name.removeprefix("seed_"),
            "episode": str(directory), "accepted_compactions": len(compactions),
            "compactions": compactions}


def triage(experiment: Path, task_index: Path, follow: int = 3) -> dict:
    if follow < 0:
        raise ValueError("follow must be nonnegative")
    numbers = {task: number for number, task in
               enumerate(json.loads(task_index.read_text()), 1)}
    episodes = []
    for path in sorted((experiment / "summary32k").glob("*/seed_*/result.json")):
        result = json.loads(path.read_text())
        if result.get("status") != "complete":
            continue
        directory = path.parent
        if not (directory / "trajectory.json").is_file():
            continue
        episodes.append(inspect_episode(directory, numbers.get(directory.parent.name), follow))
    return {"experiment": str(experiment), "scope": "completed summary32k episodes with trajectories",
            "semantic_fidelity": "manual review required",
            "completed_episodes": len(episodes),
            "accepted_compactions": sum(row["accepted_compactions"] for row in episodes),
            "flagged_results": sum(len(comp["findings"]) for row in episodes
                                   for comp in row["compactions"]),
            "episodes": episodes}


def markdown(report: dict) -> str:
    lines = [f"# ReSum summary triage: {report['experiment']}", "",
             f"Completed episodes: {report['completed_episodes']}; accepted compactions: "
             f"{report['accepted_compactions']}; flagged results: {report['flagged_results']}.",
             "Semantic fidelity requires manual review."]
    for row in report["episodes"]:
        lines.extend(["", f"## #{row['task_number']} {row['task_id']} seed {row['seed']}",
                      f"Episode: `{row['episode']}`; compactions: {row['accepted_compactions']}"])
        for comp in row["compactions"]:
            lines.extend(["", f"### Messages [{comp['source_start']}, {comp['source_end']})",
                          f"Summary SHA256: `{comp['summary_sha256']}`",
                          f"Summary excerpt: {comp['summary_excerpt']}"])
            for finding in comp["findings"]:
                lines.append(f"- Result {finding['result_index']} (exit {finding['exit_code']}): "
                             f"`{finding['command_head']}`; {finding['result_excerpt']}")
                for action in finding["following_actions"]:
                    lines.append(f"  - Following result {action['result_index']} "
                                 f"(exit {action['exit_code']}"
                                 f"{', after source_end' if action['after_source_end'] else ''}): "
                                 f"`{action['command_head']}`")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--task-index", type=Path,
                        default=Path(__file__).resolve().parents[1] / "task_ids.json")
    parser.add_argument("--follow", type=int, default=3,
                        help="Subsequent bash results to show within each source interval")
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    args = parser.parse_args()
    report = triage(args.experiment, args.task_index, args.follow)
    print(markdown(report) if args.format == "markdown" else json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
