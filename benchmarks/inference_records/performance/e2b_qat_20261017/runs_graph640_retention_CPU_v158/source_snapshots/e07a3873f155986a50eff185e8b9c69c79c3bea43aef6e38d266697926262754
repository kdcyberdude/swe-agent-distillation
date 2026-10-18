"""Evidence survives retries and result cleanup without collecting unrelated files."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import retain_inference as retention
import run_one as runner


@pytest.fixture
def episode(tmp_path, monkeypatch):
    results = tmp_path / "results"
    directory = results / "model/mini-swe-agent/fastapi_5077"
    directory.mkdir(parents=True)
    ids = tmp_path / "task_ids.json"
    ids.write_text(json.dumps([f"other_{n}" for n in range(20)] + ["fastapi_5077"]))
    monkeypatch.setattr(retention, "RESULTS", results)
    monkeypatch.setattr(retention, "RECORDS", tmp_path / "records")
    monkeypatch.setattr(retention, "TASK_IDS", ids)
    (directory / "result.json").write_text(json.dumps({
        "model": "model", "harness": "mini-swe-agent", "instance_id": "fastapi_5077",
        "status": "complete", "grader_version": runner.GRADER_VERSION, "grader_image_id": "image"}))
    (directory / "trajectory.json").write_bytes(b'{"messages": ["exact\\nbytes"]}\n')
    return directory


def test_evidence_is_exact_and_excludes_credentials_workspaces_and_verifier_patches(episode):
    for name in ("auth.json", "workspace/private.txt", "verification_patches/test.patch"):
        p = episode / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("must not be retained")
    session = episode / "sessions/conversation.jsonl"
    session.parent.mkdir()
    session.write_text('{"response": "preserve this"}\n')
    for name in ('provider_calls.jsonl', 'model_route.jsonl', 'compaction_monitor.jsonl'):
        (episode / name).write_text('{"fixture": "inference usage and routing"}\n')
    destination = retention.retain_episode(episode)
    assert (destination / "trajectory.json").read_bytes() == (episode / "trajectory.json").read_bytes()
    assert (destination / "sessions/conversation.jsonl").read_bytes() == session.read_bytes()
    for name in ('provider_calls.jsonl', 'model_route.jsonl', 'compaction_monitor.jsonl'):
        assert (destination / name).read_bytes() == (episode / name).read_bytes()
    assert not (destination / "auth.json").exists()
    assert not (destination / "workspace").exists()
    assert not (destination / "verification_patches").exists()
    assert json.loads((destination / "retention_manifest.json").read_text())["task_number"] == 21


def test_snapshot_is_idempotent_and_changed_evidence_does_not_replace_prior_bytes(episode):
    first = retention.retain_episode(episode)
    original = (first / "trajectory.json").read_bytes()
    assert retention.retain_episode(episode) == first
    (episode / "trajectory.json").write_text('{"messages": ["next attempt"]}')
    second = retention.retain_episode(episode)
    assert second != first
    assert (first / "trajectory.json").read_bytes() == original


def test_modified_retained_bytes_are_reported(episode):
    destination = retention.retain_episode(episode)
    (destination / "trajectory.json").write_text("changed")
    with pytest.raises(RuntimeError, match="was modified"):
        retention.retain_episode(episode)


def test_large_record_chunks_reassemble_without_losing_bytes(episode, monkeypatch):
    monkeypatch.setattr(retention, "MAX_FILE_BYTES", 32)
    payload = b'{"content":"' + b"generated output " * 40 + b'"}\n'
    (episode / "events.jsonl").write_bytes(payload)
    destination = retention.retain_episode(episode)
    manifest = json.loads((destination / "retention_manifest.json").read_text())
    parts = [destination / path for path in manifest["files"]["events.jsonl"]["stored_paths"]]
    assert all(path.stat().st_size <= 32 for path in parts)
    assert b"".join(path.read_bytes() for path in parts) == payload
    assert retention.retain_episode(episode) == destination


def test_partial_json_and_external_output_paths_are_preserved(episode):
    (episode / "result.json").write_text('{"status":')
    retention.RESULTS = episode.parent / "different_results"
    destination = retention.retain_episode(episode)
    assert "external" in destination.parts
    assert (destination / "result.json").read_bytes() == b'{"status":'
    assert json.loads((destination / "retention_manifest.json").read_text())["status"] is None


def test_symlinked_files_are_not_collected(episode, tmp_path):
    target = tmp_path / "credential.json"
    target.write_text("private")
    (episode / "events.jsonl").symlink_to(target)
    destination = retention.retain_episode(episode)
    assert not (destination / "events.jsonl").exists()


def test_cached_episode_is_retained_without_another_model_run(episode, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_one", "--model", "model", "--harness", "mini-swe-agent",
                                    "--instance", "fastapi_5077", "--output-dir", str(episode),
                                    "--base-url", "http://127.0.0.1:8000/v1"])
    monkeypatch.setattr(runner, "load_task", lambda _: {})
    monkeypatch.setattr(runner, "grader_image_id", lambda: "image")
    monkeypatch.setattr(runner, "start_workspace", lambda *_: pytest.fail("cached episode reran"))
    runner.main()
    assert list(retention.RECORDS.rglob("trajectory.json"))


def test_partial_attempt_is_retained_before_retry(episode, monkeypatch):
    monkeypatch.setattr(runner, "command", lambda *_args, **_kwargs:
                        SimpleNamespace(returncode=0, stdout="generated patch"))
    (episode / "workspace").mkdir()
    prior = runner.preserve_prior_attempt(episode)
    assert prior is not None
    assert any(p.read_text() == "generated patch" for p in retention.RECORDS.rglob("workspace.patch"))


@pytest.mark.parametrize("failed", [False, True])
def test_final_episode_and_failed_generation_are_retained(episode, monkeypatch, failed):
    monkeypatch.setattr(sys, "argv", ["run_one", "--model", "model", "--harness", "mini-swe-agent",
                                    "--instance", "fastapi_5077", "--output-dir", str(episode),
                                    "--base-url", "http://127.0.0.1:8000/v1", "--force"])
    monkeypatch.setattr(runner, "load_task", lambda _: {"repo": "repo", "base_commit": "base"})
    monkeypatch.setattr(runner, "grader_image_id", lambda: "image")
    monkeypatch.setattr(runner, "harness_version", lambda _: "harness-version")
    monkeypatch.setattr(runner, "model_revision", lambda _: "model-version")
    monkeypatch.setattr(runner, "command", lambda *_args, **_kwargs:
                        SimpleNamespace(returncode=0, stdout="revision"))

    def start_workspace(*_):
        workspace = episode / "workspace"
        workspace.mkdir()
        return workspace

    def generate(*_args, **_kwargs):
        (episode / "trajectory.json").write_text('{"messages": ["actual generation"]}')
        if failed:
            raise RuntimeError("model call failed after partial output")
        return {"exit_code": 0}

    monkeypatch.setattr(runner, "start_workspace", start_workspace)
    monkeypatch.setattr(runner, "start_telemetry_proxy", lambda *_: (None, "http://local"))
    monkeypatch.setattr(runner, "stop_telemetry_proxy", lambda *_: None)
    monkeypatch.setattr(runner, "run_mini", generate)
    monkeypatch.setattr(runner, "summarize_usage", lambda *_: {})
    monkeypatch.setattr(runner, "summarize_telemetry", lambda *_: {})
    monkeypatch.setattr(runner, "collect_patch", lambda *_: "generated patch")
    monkeypatch.setattr(runner, "verify", lambda *_: {"resolved": True})
    runner.main()
    record = json.loads((episode / "result.json").read_text())
    assert record["status"] == ("error" if failed else "complete")
    retained = list(retention.RECORDS.rglob("result.json"))
    assert any(p.read_bytes() == (episode / "result.json").read_bytes() for p in retained)
    assert any(p.read_text() == '{"messages": ["actual generation"]}'
               for p in retention.RECORDS.rglob("trajectory.json"))
