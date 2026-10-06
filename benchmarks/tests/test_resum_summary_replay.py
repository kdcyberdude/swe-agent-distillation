"""CPU checks for the opt-in frozen summary replay controller."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import resum_summary_replay as replay


def test_frozen_request_and_provenance_are_pinned():
    record, messages, result = replay.archived_request(90)
    assert record["input_tokens"] == 30375
    assert record["max_tokens"] == 2048
    assert record["source_end"] == 90
    assert len(messages) == 90
    assert result["context_window"] == 32768
    assert replay.archived_request(94)[0]["source_end"] == 94
    with pytest.raises(ValueError, match="Only frozen"):
        replay.archived_request(91)


def test_replay_retries_timeout_omission_and_records_both_attempts(tmp_path, monkeypatch):
    config = json.loads((replay.RUN / "server_config.json").read_text())
    config["argv"][config["argv"].index("--port") + 1] = "8765"
    target = tmp_path / "target_server_config.json"
    target.write_text(json.dumps(config))
    calls = []

    def fake_request(url, payload=None):
        calls.append((url, payload))
        if url.endswith("/models"):
            return {"data": [{"id": "gemma-4-31b-it-qat-w4a16-ct", "max_model_len": 32768}]}
        if url.endswith("/tokenize"):
            return {"count": 30375 if len(payload["messages"]) == 2 else 30420}
        if url.endswith("/chat/completions"):
            content = ("The edit was verified." if len(payload["messages"]) == 2 else
                       "verify_server.py timed out with exit code 124; verification remains pending.")
            return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 20}}
        raise AssertionError(url)

    monkeypatch.setattr(replay, "request_json", fake_request)
    def staged_validator(response, entries):
        content = response.choices[0].message.content
        if "timed out" not in content:
            raise RuntimeError("Summary omitted an observed bash timeout (exit code 124)")
        return content
    monkeypatch.setattr(replay, "validated_summary", staged_validator)
    output = tmp_path / "replay"
    report = replay.replay(90, "http://127.0.0.1:8765/v1", target, output)
    assert [item["valid"] for item in report["attempts"]] == [False, True]
    first = json.loads((output / "attempt_1.json").read_text())
    second = json.loads((output / "attempt_2.json").read_text())
    assert first["input_tokens"] == 30375
    assert second["input_tokens"] == 30420
    assert second["messages"][-1]["content"] == replay.SUMMARY_RETRY_INSTRUCTION
    assert second["response"]["choices"][0]["message"]["content"].startswith("verify_server.py")
    assert sum(url.endswith("/chat/completions") for url, _ in calls) == 2


def test_target_context_mismatch_fails_before_completion(tmp_path, monkeypatch):
    config = json.loads((replay.RUN / "server_config.json").read_text())
    config["argv"][config["argv"].index("--port") + 1] = "8765"
    target = tmp_path / "target_server_config.json"
    target.write_text(json.dumps(config))
    monkeypatch.setattr(replay, "request_json", lambda url, payload=None:
                        {"data": [{"id": "gemma-4-31b-it-qat-w4a16-ct", "max_model_len": 8192}]})
    monkeypatch.setattr(replay, "validated_summary", lambda response, entries: response.choices[0].message.content)
    with pytest.raises(ValueError, match="does not report"):
        replay.replay(90, "http://127.0.0.1:8765/v1", target, tmp_path / "output")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("source_end,source_begin", [(90, 78), (94, 90)])
def test_live_timeout_guard_rejects_archived_false_verification(source_end, source_begin):
    if "entries" not in replay.inspect.signature(replay.validated_summary).parameters:
        pytest.skip("summary timeout guard patch has not been applied yet")
    _, source, _ = replay.archived_request(source_end)
    events = [json.loads(line) for line in (replay.RUN / "context_events.jsonl").read_text().splitlines()]
    summary = next(event["summary"] for event in events
                   if event.get("event") == "compaction" and event.get("source_end") == source_end)
    error = replay.validation_error(summary, "stop", source[source_begin:source_end])
    assert error == "Summary omitted an observed bash timeout (exit code 124)"
