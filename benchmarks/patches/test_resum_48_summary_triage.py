"""Synthetic trajectory checks for the read-only ReSum triage utility."""

import json
from pathlib import Path

from resum_48_summary_triage import triage


def assistant(call_id: str, command: str) -> dict:
    return {"role": "assistant", "tool_calls": [{"id": call_id,
            "function": {"name": "bash", "arguments": json.dumps({"command": command})}}]}


def result(call_id: str, code: int, output: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id,
            "content": f"<returncode>{code}</returncode>\n{output}"}


def test_zero_exit_warning_nonzero_and_exclusive_boundary(tmp_path: Path) -> None:
    experiment = tmp_path / "experiment"
    episode = experiment / "summary32k" / "rich_4070" / "seed_42"
    episode.mkdir(parents=True)
    messages = [
        {"role": "system", "content": "task"},
        assistant("warn", "cat <<EOF > rich/logging.py\n$(bad)\nEOF"),
        result("warn", 0, "bash: bad: command not found\nwarning: heredoc expansion failed"),
        assistant("fail", "pytest -q"),
        result("fail", 1, "FAILED test_logging.py"),
        assistant("verify", "python -m py_compile rich/logging.py"),
        result("verify", 0, "compiled"),
        assistant("boundary", "pytest -q tests/test_logging.py"),
        result("boundary", 2, "FAILED after boundary"),
    ]
    (episode / "result.json").write_text(json.dumps({"status": "complete"}))
    (episode / "trajectory.json").write_text(json.dumps({"messages": messages}))
    (episode / "context_events.jsonl").write_text(
        json.dumps({"event": "compaction", "source_end": 8,
                    "summary": "Editing failed; compile then test."}) + "\n" +
        json.dumps({"event": "compaction", "source_end": 9,
                    "summary": "Test failed."}) + "\n")
    task_index = tmp_path / "task_ids.json"
    task_index.write_text(json.dumps(["rich_4070"]))

    report = triage(experiment, task_index)
    assert (report["completed_episodes"], report["accepted_compactions"],
            report["flagged_results"]) == (1, 2, 3)
    first, second = report["episodes"][0]["compactions"]
    assert (first["source_start"], first["source_end"]) == (0, 8)
    assert [row["exit_code"] for row in first["findings"]] == [0, 1]
    assert "command not found" in first["findings"][0]["diagnostic"]
    assert "warning:" in first["findings"][0]["result_excerpt"]
    assert first["findings"][1]["following_actions"][0]["command_head"].startswith("python -m py_compile")
    assert first["findings"][1]["following_actions"][1]["after_source_end"] is True
    assert [row["result_index"] for row in second["findings"]] == [8]


def test_complete_episode_without_compaction_events(tmp_path: Path) -> None:
    episode = tmp_path / "experiment/summary32k/rich_4070/seed_42"
    episode.mkdir(parents=True)
    (episode / "result.json").write_text(json.dumps({"status": "complete"}))
    (episode / "trajectory.json").write_text(json.dumps({"messages": []}))
    task_index = tmp_path / "task_ids.json"
    task_index.write_text(json.dumps(["rich_4070"]))
    report = triage(tmp_path / "experiment", task_index)
    assert report["completed_episodes"] == 1
    assert report["accepted_compactions"] == 0
