"""Focused checks for the opt-in mini-SWE request history manager."""

import json
from pathlib import Path
from types import SimpleNamespace

import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from resum_context import ContextManager, command_result_anchors


class FakeContext(ContextManager):
    def tokenize(self, messages, *, tools):
        # Deterministic stand-in for the serving tokenizer. It charges for
        # rendered content and tool call arguments, so whole-pair budgeting is tested.
        count = 20 + sum(len(json.dumps(message)) // 4 for message in messages)
        if tools and self.tool_schema:
            count += 20
        return count, list(range(count))


def interaction(index, observation_size=1200):
    call_id = f"call-{index}"
    return [
        {"role": "assistant", "content": f"Inspect file {index}",
         "tool_calls": [{"id": call_id, "type": "function",
                         "function": {"name": "bash", "arguments": json.dumps({"command": f"cat file{index}"})}}]},
        {"role": "tool", "tool_call_id": call_id,
         "content": f"result {index} " + "x" * observation_size,
         "extra": {"raw_output": "x" * observation_size}},
    ]


def manager(tmp_path, *, mode="summary", context=5000, threshold=700,
            summary_query=None, model_query=None):
    if summary_query is None:
        summary_query = lambda messages, max_tokens: SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Paths and tests retained."))],
            usage=SimpleNamespace(completion_tokens=7))
    if model_query is None:
        model_query = lambda messages, max_tokens: {"messages": messages, "max_tokens": max_tokens}
    return FakeContext(
        model="fake", tokenize_base="http://localhost:1/v1", run_dir=tmp_path,
        mode=mode, context=context, max_output_tokens=500, threshold=threshold,
        summary_max_tokens=300, temperature=0.6, top_p=0.95, seed=42,
        tool_schema={"type": "function", "function": {"name": "bash"}},
        prepare_messages=lambda messages: [{key: value for key, value in message.items() if key != "extra"}
                                           for message in messages],
        model_query=model_query, summary_query=summary_query, safety_margin=20,
        task_id="test_1", rollout_id="test_1/run")


def test_tokenize_endpoint_uses_server_root_for_both_base_forms(tmp_path):
    for base in ("http://localhost:8010", "http://localhost:8010/v1"):
        context = FakeContext(
            model="fake", tokenize_base=base, run_dir=tmp_path,
            mode="append", context=5000, max_output_tokens=500,
            threshold=700, summary_max_tokens=300, temperature=None,
            top_p=None, seed=None, tool_schema=None,
            prepare_messages=lambda messages: messages,
            model_query=lambda messages, max_tokens: None,
            summary_query=lambda messages, max_tokens: None)
        assert context.tokenize_url == "http://localhost:8010/tokenize"


def full_messages(*groups):
    return [{"role": "system", "content": "System rules"},
            {"role": "user", "content": "Original issue: fix the parser"}] + [
                item for group in groups for item in group]


def assert_complete_pairs(messages):
    for index, message in enumerate(messages):
        if message["role"] == "tool":
            previous = messages[index - 1]
            assert previous["role"] == "assistant"
            assert message["tool_call_id"] in [call["id"] for call in previous["tool_calls"]]


def test_recent_preserves_task_and_complete_tool_pairs(tmp_path):
    context = manager(tmp_path, mode="recent", threshold=400)
    original = full_messages(*(interaction(index) for index in range(4)))
    output = context.query(original)
    assert output["messages"][0]["content"] == "System rules"
    assert output["messages"][1]["content"] == "Original issue: fix the parser"
    assert_complete_pairs(output["messages"])
    assert len(output["messages"]) < len(original)
    assert output["max_tokens"] == 500


def test_summary_batches_blocks_and_compacts_twice(tmp_path):
    summary_prompts = []

    def summarize(messages, max_tokens):
        summary_prompts.append(messages)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Known: parser.py changed"))],
                               usage=SimpleNamespace(completion_tokens=8))

    context = manager(tmp_path, summary_query=summarize)
    groups = [interaction(index) for index in range(4)]
    first = context.query(full_messages(*groups))
    assert len(summary_prompts) == 1  # Three old blocks fit one summary request.
    assert "Original issue: fix the parser" in summary_prompts[0][1]["content"]
    assert_complete_pairs(first["messages"])
    groups.extend(interaction(index) for index in range(4, 7))
    second = context.query(full_messages(*groups))
    assert len(summary_prompts) == 2
    assert context.stats["summary_count"] == 2
    assert "Known: parser.py changed" in second["messages"][2]["content"]
    assert_complete_pairs(second["messages"])
    assert context.summary_cursor == len(full_messages(*groups)) - 2


def test_failed_command_anchor_matches_tool_call_and_respects_summary_budget(tmp_path):
    failed = interaction(0)
    failed[1]["content"] = (" \n<returncode>2</returncode>\n<output>"
                            "unexpected EOF in rich/logging.py</output>")
    unrelated = {"role": "tool", "tool_call_id": "not-a-matching-call",
                 "content": "<returncode>3</returncode><output>ignore me</output>"}
    echoed = interaction(3)
    echoed[1]["content"] = "<output>literal <returncode>9</returncode> from a file</output>"
    nonstring = interaction(4)
    nonstring[0]["tool_calls"][0]["function"]["arguments"] = json.dumps({"command": ["cat", "file4"]})
    nonstring[1]["content"] = "<returncode>2</returncode><output>bad command</output>"
    no_match = interaction(5)
    no_match[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"command": "grep -r KeyboardException ."})
    no_match[1]["content"] = "<returncode>1</returncode><output>\n</output>"
    anchor = command_result_anchors(failed + [unrelated] + echoed + nonstring + no_match)
    assert "cat file0" in anchor
    assert "exit code 2" in anchor
    assert "unexpected EOF" in anchor
    assert "ignore me" not in anchor
    assert "cat file3" not in anchor and "bad command" not in anchor
    assert "KeyboardException" not in anchor

    context = manager(tmp_path)
    context.query(full_messages(failed, interaction(1), interaction(2)))
    requests = [json.loads(line) for line in (tmp_path / "context_requests.jsonl").read_text().splitlines()]
    summary = next(record for record in requests if record["kind"] == "summary")
    assert "Observed nonzero command results" in summary["messages"][-1]["content"]
    assert "cat file0" in summary["messages"][-1]["content"]
    assert summary["input_tokens"] + summary["max_tokens"] <= context.context - context.safety_margin


def test_failed_command_anchor_keeps_only_three_short_recent_failures():
    groups = [interaction(index) for index in range(5)]
    for group in groups:
        group[1]["content"] = "<returncode>1</returncode><output>" + "x" * 2000 + "</output>"
    anchor = command_result_anchors([message for group in groups for message in group])
    assert "cat file0" not in anchor and "cat file1" not in anchor
    assert all(f"cat file{index}" in anchor for index in (2, 3, 4))
    assert anchor.count("exit code 1") == 3
    assert len(anchor) < 2200


def test_zero_exit_bash_diagnostic_is_reported_without_claiming_edit_failed():
    group = interaction(0)
    group[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"command": "cat <<EOF > src/httpx/_network.py\ncontent\nEOF"})
    group[1]["content"] = ("<returncode>0</returncode><output>"
                           "bash: line 1: None: command not found\n</output>")
    anchor = command_result_anchors(group)
    assert "Observed command results requiring review" in anchor
    assert "exit code 0" in anchor
    assert "None: command not found" in anchor
    assert "does not prove the entire edit failed" in anchor
    group[1]["content"] = "<returncode>0</returncode><output>plain output</output>"
    assert command_result_anchors(group) == ""


def test_large_observation_is_bounded_in_all_modes_but_full_trace_survives(tmp_path):
    original = full_messages(interaction(0, 200_000))
    for mode in ("append", "recent", "summary"):
        directory = tmp_path / mode
        directory.mkdir()
        context = manager(directory, mode=mode, context=5000, threshold=3000)
        output = context.query(original)
        assert len(output["messages"][-1]["content"]) < 13000
        assert len(original[-1]["content"]) > 200_000
        assert_complete_pairs(output["messages"])
        request = json.loads((directory / "context_requests.jsonl").read_text().splitlines()[-1])
        assert request["input_tokens"] + request["max_tokens"] <= context.context - context.safety_margin


def test_summary_failure_is_recorded_and_not_silently_replaced(tmp_path):
    calls = []

    def fail(messages, max_tokens):
        calls.append(1)
        raise RuntimeError("summary API failure")

    context = manager(tmp_path, summary_query=fail)
    try:
        context.query(full_messages(*(interaction(index) for index in range(3))))
    except RuntimeError as error:
        assert "summary API failure" in str(error)
    else:
        assert False, "summary failure must propagate"
    assert len(calls) == 2
    assert context.stats["context_errors"] == ["summary API failure"]
    assert context.stats["summary_input_tokens"] == 0
    assert context.stats["summary_output_tokens"] == 0
    assert json.loads((tmp_path / "context_events.jsonl").read_text().splitlines()[-1])["event"] == "summary_error"


def summary_response(content, *, finish_reason="stop", tokens=7):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content),
                                 finish_reason=finish_reason)],
        usage=SimpleNamespace(completion_tokens=tokens))


@pytest.mark.parametrize("first", [
    summary_response("unfinished summary", finish_reason="length", tokens=300),
    summary_response("<thought> I will rewrite the file", tokens=12),
    summary_response("Progress: ```bash\ncat > file", tokens=15),
])
def test_malformed_summary_gets_corrective_retry_without_entering_history(tmp_path, monkeypatch, first):
    monkeypatch.setattr("resum_context.time.sleep", lambda seconds: None)
    prompts = []
    responses = iter([first, summary_response("Verified: parser.py changed; rerun pytest.")])

    def summarize(messages, max_tokens):
        prompts.append(messages)
        return next(responses)

    context = manager(tmp_path, summary_query=summarize)
    output = context.query(full_messages(*(interaction(index) for index in range(3))))
    assert len(prompts) == 2
    assert prompts[1] != prompts[0]
    assert "factual progress summary" in prompts[1][-1]["content"]
    assert "Verified: parser.py changed" in output["messages"][2]["content"]
    assert first.choices[0].message.content not in output["messages"][2]["content"]
    assert context.stats["summary_count"] == 1
    assert context.stats["summary_output_tokens"] == first.usage.completion_tokens + 7
    requests = [json.loads(line) for line in (tmp_path / "context_requests.jsonl").read_text().splitlines()]
    summary_requests = [record for record in requests if record["kind"] == "summary"]
    assert [record["attempt"] for record in summary_requests] == [1, 2]
    assert [record["request_kind"] for record in summary_requests] == ["summary_rejected", "summary"]
    assert all(record["input_tokens"] + record["max_tokens"] <= context.context - context.safety_margin
               for record in summary_requests)
    events = [json.loads(line) for line in (tmp_path / "context_events.jsonl").read_text().splitlines()]
    assert [event["event"] for event in events] == ["summary_rejected", "compaction"]
    assert events[0]["content"] == first.choices[0].message.content
    assert events[0]["output_tokens"] == first.usage.completion_tokens
    assert events[0]["finish_reason"] == first.choices[0].finish_reason
    assert events[-1]["attempts"] == 2
    assert events[-1]["finish_reason"] == "stop"


def test_two_malformed_summaries_fail_closed_and_log_error(tmp_path, monkeypatch):
    monkeypatch.setattr("resum_context.time.sleep", lambda seconds: None)
    agent_calls = []
    context = manager(tmp_path,
                      summary_query=lambda messages, max_tokens:
                          summary_response("<thought> still not a summary"),
                      model_query=lambda messages, max_tokens: agent_calls.append(1))
    with pytest.raises(RuntimeError, match="visible internal thoughts"):
        context.query(full_messages(*(interaction(index) for index in range(3))))
    assert agent_calls == []
    assert context.summary == ""
    assert context.summary_cursor == 2
    assert context.stats["summary_count"] == 0
    assert len(context.stats["context_errors"]) == 1
    requests = [json.loads(line) for line in (tmp_path / "context_requests.jsonl").read_text().splitlines()]
    assert [record["request_kind"] for record in requests] == ["summary_rejected", "summary_rejected"]
    events = [json.loads(line) for line in (tmp_path / "context_events.jsonl").read_text().splitlines()]
    assert [event["event"] for event in events] == ["summary_rejected", "summary_rejected", "summary_error"]


def test_hard_token_budget_rejects_oversize_before_model_call(tmp_path):
    called = []
    context = manager(tmp_path, mode="append", context=400, threshold=100,
                      model_query=lambda messages, max_tokens: called.append(1))
    try:
        context.query(full_messages(interaction(0)))
    except RuntimeError as error:
        assert "fewer than 512 output tokens" in str(error)
    else:
        assert False, "oversize request must fail locally"
    assert not called


def test_failed_model_query_keeps_unique_capture_indices_across_retry(tmp_path):
    context = None

    def captured_then_retried(messages, max_tokens):
        with (tmp_path / "training_calls.jsonl").open("a") as output:
            output.write(json.dumps({"segment_index": context.current_request_index,
                                     "prompt_token_ids": context.last_token_ids}) + "\n")
        if context.current_request_index == 0:
            raise RuntimeError("outer agent retries this captured response")
        return {"messages": messages, "max_tokens": max_tokens}

    context = manager(tmp_path, model_query=captured_then_retried)
    with pytest.raises(RuntimeError, match="outer agent retries"):
        context.query(full_messages())
    assert context.current_request_index is None
    context.query(full_messages(*(interaction(index) for index in range(3))))
    assert context.agent_call_index == 2
    assert context.current_request_index is None
    requests = [json.loads(line) for line in (tmp_path / "context_requests.jsonl").read_text().splitlines()]
    agent_requests = [record for record in requests if record["request_kind"] == "agent"]
    summary_requests = [record for record in requests if record["request_kind"] == "summary"]
    captures = [json.loads(line) for line in (tmp_path / "training_calls.jsonl").read_text().splitlines()]
    assert [record["segment_index"] for record in agent_requests] == [0, 1]
    assert [record["segment_index"] for record in captures] == [0, 1]
    assert [record["prompt_token_ids"] for record in captures] == [
        record["input_token_ids"] for record in agent_requests]
    assert [record["segment_index"] for record in summary_requests] == [1]


def test_successful_model_queries_reserve_matching_capture_indices(tmp_path):
    context = None
    captures = []

    def captured(messages, max_tokens):
        captures.append((context.current_request_index, list(context.last_token_ids)))
        return {"messages": messages, "max_tokens": max_tokens}

    context = manager(tmp_path, model_query=captured)
    context.query(full_messages())
    context.query(full_messages(interaction(0)))
    requests = [json.loads(line) for line in (tmp_path / "context_requests.jsonl").read_text().splitlines()]
    agents = [record for record in requests if record["request_kind"] == "agent"]
    assert [record["segment_index"] for record in agents] == [0, 1]
    assert captures == [(record["segment_index"], record["input_token_ids"])
                        for record in agents]
    assert context.agent_call_index == 2
    assert context.current_request_index is None


def bash_result(index, command, code, output=""):
    group = interaction(index)
    group[0]["tool_calls"][0]["function"]["arguments"] = json.dumps({"command": command})
    group[1]["content"] = f"<returncode>{code}</returncode><output>{output}</output>"
    return group


def test_timeout_summary_retries_then_preserves_status(tmp_path, monkeypatch):
    monkeypatch.setattr("resum_context.time.sleep", lambda seconds: None)
    responses = iter([summary_response("verify_server.py verified the fix."),
                      summary_response("verify_server.py timed out (exit code 124); runtime behavior remains unverified.")])
    context = manager(tmp_path, summary_query=lambda messages, max_tokens: next(responses))
    groups = [bash_result(0, "python3 verify_server.py", 124, "Internal Server Error\nTraceback"),
              interaction(1), interaction(2)]
    context.query(full_messages(*groups))
    assert context.stats["summary_count"] == 1
    assert "timed out" in context.summary
    events = [json.loads(line) for line in (tmp_path / "context_events.jsonl").read_text().splitlines()]
    assert [event["event"] for event in events] == ["summary_rejected", "compaction"]
    assert "omitted an observed bash timeout" in events[0]["error"]
    assert events[1]["attempts"] == 2


def test_timeout_summary_cannot_claim_verification_without_later_test(tmp_path, monkeypatch):
    monkeypatch.setattr("resum_context.time.sleep", lambda seconds: None)
    context = manager(tmp_path, threshold=300, summary_query=lambda messages, max_tokens:
                      summary_response("verify_server.py timed out; the edits are verified."))
    groups = [bash_result(0, "python3 verify_server.py", 124, "Traceback"),
              bash_result(1, "python3 -c 'print(1)'", 0, "1"), interaction(2)]
    with pytest.raises(RuntimeError, match="without a later successful test"):
        context.query(full_messages(*groups))
    assert context.summary_cursor == 2
    assert context.stats["summary_count"] == 0


def test_later_successful_test_allows_verification_after_reported_timeout():
    entries = (bash_result(0, "python3 verify_server.py", 124) +
               bash_result(1, "python3 verify_server.py", 0))
    from resum_context import summary_evidence_error
    assert summary_evidence_error("First run timed out; verify_server.py then passed and verified the fix.", entries) is None


def test_timeout_guard_ignores_unmatched_results_and_grep_no_match():
    from resum_context import summary_evidence_error
    entries = bash_result(0, "grep -r missing .", 1)
    entries.append({"role": "tool", "tool_call_id": "unknown",
                    "content": "<returncode>124</returncode><output>timeout</output>"})
    assert summary_evidence_error("The edit was verified.", entries) is None


def test_timeout_retry_instruction_warns_about_success_inference_within_budget(tmp_path, monkeypatch):
    from resum_context import SUMMARY_RETRY_INSTRUCTION
    monkeypatch.setattr("resum_context.time.sleep", lambda seconds: None)
    prompts = []
    responses = iter([summary_response("verify_server.py verified the second request."),
                      summary_response("verify_server.py timed out at exit code 124 with a traceback; edits unverified.")])

    def summarize(messages, max_tokens):
        prompts.append(messages)
        return next(responses)

    context = manager(tmp_path, summary_query=summarize)
    groups = [bash_result(0, "python3 verify_server.py", 124,
                          "HTTP/1.1 200 OK\nInternal Server Error\nTraceback"),
              interaction(1), interaction(2)]
    context.query(full_messages(*groups))
    assert len(prompts) == 2
    retry = prompts[1][-1]["content"]
    assert retry == SUMMARY_RETRY_INSTRUCTION
    assert "earlier HTTP 200 does not prove a later request succeeded" in retry
    assert "timeout and traceback" in retry
    assert "label edits unverified" in retry
    assert context.stats["summary_count"] == 1
    assert context.stats["max_observed_context_tokens"] + context.summary_max_tokens <= context.context - context.safety_margin
