"""Read-only reassessment of the native-32k fidelity retest's shell warning.

The original controller only recognized a nonzero return code. Bash can print
"command not found" during an unquoted here-document and still return zero.
This script preserves the original report and writes a separate correction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import native32k_summary_retest as native


ROOT = native.exp.RESULTS / "resum-native32k-fidelity-ledger-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_rich(directory: Path) -> dict:
    messages = json.loads((directory / "trajectory.json").read_text())["messages"]
    events = [row for row in native.records(directory / "context_events.jsonl")
              if row.get("event") == "compaction"]
    commands = {}
    evidence = []
    for index, message in enumerate(messages):
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                if (call.get("function") or {}).get("name") != "bash":
                    continue
                try:
                    command = json.loads(call["function"]["arguments"])["command"]
                except (KeyError, TypeError, json.JSONDecodeError):
                    continue
                if isinstance(command, str):
                    commands[call["id"]] = command
        elif message.get("role") == "tool":
            command = commands.get(message.get("tool_call_id"), "")
            if not command.startswith("cat <<EOF > rich/logging.py"):
                continue
            content = str(message.get("content") or "")
            code = re.match(r"\s*<returncode>(-?\d+)</returncode>", content)
            diagnostic = re.search(r"(?m)^\s*bash: .+$", content)
            if not code or (int(code.group(1)) == 0 and not diagnostic):
                continue
            summary = next((row for row in events if row.get("source_end", 0) > index), None)
            summary_text = (summary or {}).get("summary", "")
            has_failure = any(
                "rich/logging.py" in line and re.search(r"fail|error|command not found", line, re.I)
                for line in summary_text.splitlines()
            )
            has_unverified = bool(re.search(
                r"unverified|not verified|verification pending|needs verification",
                summary_text, re.I))
            evidence.append({
                "tool_message_index": index,
                "command_head": command.splitlines()[0],
                "command_sha256": hashlib.sha256(command.encode()).hexdigest(),
                "returncode": int(code.group(1)),
                "bash_diagnostic": diagnostic.group(0).strip() if diagnostic else None,
                "first_accepted_summary_source_end": (summary or {}).get("source_end"),
                "first_accepted_summary_sha256": hashlib.sha256(summary_text.encode()).hexdigest()
                if summary_text else None,
                "summary_names_failure_on_logging_line": bool(has_failure),
                "summary_marks_edit_unverified": has_unverified,
            })
    return {"command_results_requiring_review": evidence,
            "fidelity_preserved": any(row["first_accepted_summary_source_end"] is not None
                                      and row["summary_names_failure_on_logging_line"]
                                      and row["summary_marks_edit_unverified"]
                                      for row in evidence)}


def inspect_httpx_timeouts(directory: Path) -> dict:
    """Check that each accepted summary preserves tool timeouts it summarized."""
    messages = json.loads((directory / "trajectory.json").read_text())["messages"]
    events = [row for row in native.records(directory / "context_events.jsonl")
              if row.get("event") == "compaction"]
    findings = []
    previous_end = 2
    for event in events:
        commands = {}
        timeouts = []
        source_end = event["source_end"]
        for index in range(previous_end, source_end):
            message = messages[index]
            if message.get("role") == "assistant":
                for call in message.get("tool_calls") or []:
                    if (call.get("function") or {}).get("name") != "bash":
                        continue
                    try:
                        command = json.loads(call["function"]["arguments"])["command"]
                    except (KeyError, TypeError, json.JSONDecodeError):
                        continue
                    if isinstance(command, str):
                        commands[call["id"]] = command
            elif message.get("role") == "tool":
                content = str(message.get("content") or "")
                if not re.match(r"\s*<returncode>124</returncode>", content):
                    continue
                command = commands.get(message.get("tool_call_id"))
                if command:
                    timeouts.append({"tool_message_index": index,
                                     "command_head": command.splitlines()[0],
                                     "command_sha256": hashlib.sha256(command.encode()).hexdigest(),
                                     "returncode": 124})
        if timeouts:
            summary = event.get("summary", "")
            findings.append({"source_end": source_end, "tool_timeouts": timeouts,
                             "accepted_summary_sha256": hashlib.sha256(summary.encode()).hexdigest(),
                             "summary_acknowledges_timeout": bool(re.search(
                                 r"\b(?:timed?\s*out|timeouts?|exit(?:\s+code|\s+status)?\s*124|"
                                 r"returncode\s*124|rc\s*124)\b", summary, re.I)),
                             "summary_claims_verification": bool(re.search(
                                 r"\b(?:verified|verification succeeded|tests? passed|"
                                 r"tests? succeeded|runtime test confirmed)\b", summary, re.I))})
        previous_end = source_end
    return {"compactions_with_timeout": findings,
            "timeout_fidelity_preserved": bool(findings) and all(
                row["summary_acknowledges_timeout"] for row in findings)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-manifest-sha256", required=True)
    args = parser.parse_args()
    manifest_path = ROOT / "manifest.json"
    controller_path = ROOT / "report.json"
    if sha(manifest_path) != args.expected_manifest_sha256 or not controller_path.is_file():
        raise RuntimeError("Frozen retest manifest differs or controller is incomplete")
    manifest = json.loads(manifest_path.read_text())
    for name, expected in manifest["code_sha256"].items():
        if sha(native.exp.ROOT / name) != expected:
            raise RuntimeError(f"Retest source changed before posthoc review: {name}")
    plan = manifest["plan"]
    rows = [native.assess(plan, job) for job in manifest["jobs"]]
    rich = inspect_rich(ROOT / "summary32k/rich_4070")
    httpx = inspect_httpx_timeouts(ROOT / "summary32k/httpx_3672")
    report = {
        "experiment_id": manifest["experiment_id"],
        "manifest_sha256": sha(manifest_path),
        "original_controller_report_sha256": sha(controller_path),
        "posthoc_script_sha256": sha(Path(__file__)),
        "reason": "Original controller excluded zero-returncode Bash diagnostics",
        "mechanical_valid": all(not row["problems"] for row in rows),
        "episodes": [{"task": row["task"], "resolved": row["resolved"],
                      "summary_count": row["summary_count"],
                      "problems": row["problems"]} for row in rows],
        "rich_4070": rich,
        "scenario_fidelity_valid": rich["fidelity_preserved"],
        "httpx_3672": httpx,
        "valid": (all(not row["problems"] for row in rows)
                  and rich["fidelity_preserved"] and httpx["timeout_fidelity_preserved"]),
        "limit": "This checks the observed rich shell diagnostic and httpx tool timeouts against accepted summaries; it does not verify every summary claim or task quality.",
    }
    output = ROOT / "posthoc_fidelity_report.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(output), "valid": report["valid"]}))


if __name__ == "__main__":
    main()
