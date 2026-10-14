"""Completed campaigns stay stopped when disposable results disappear."""

import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import focused_runs as campaign


@pytest.fixture
def campaign_state(tmp_path, monkeypatch):
    manifest = tmp_path / "focused_tasks.json"
    manifest.write_text('{"tasks": []}')
    state_path = tmp_path / "focused_campaign_48.json"
    monkeypatch.setattr(campaign, "MANIFEST", manifest)
    monkeypatch.setattr(campaign, "CAMPAIGN", state_path)
    monkeypatch.setattr(campaign, "RESULTS", tmp_path / "deleted_results")
    state = {"status": "complete", "harness": "mini-swe-agent",
             "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    state_path.write_text(json.dumps(state))
    return state


@pytest.mark.parametrize("group", ["5090", "4090"])
def test_completed_campaign_skips_all_work_without_results(group, campaign_state, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("completed campaign touched transient state or resources")

    for name in ("tasks", "wait_prerequisites", "winner", "serve_and_run", "note"):
        monkeypatch.setattr(campaign, name, unexpected)
    original = campaign.CAMPAIGN.read_bytes()
    campaign.run(group)
    assert "already complete" in capsys.readouterr().out
    assert campaign.CAMPAIGN.read_bytes() == original
    assert not campaign.RESULTS.exists()


@pytest.mark.parametrize("invalid", ["missing", "malformed", "list", "status", "digest", "harness"])
def test_invalid_campaign_state_cannot_launch(invalid, campaign_state, monkeypatch):
    if invalid == "missing":
        campaign.CAMPAIGN.unlink()
    elif invalid == "malformed":
        campaign.CAMPAIGN.write_text("{")
    elif invalid == "list":
        campaign.CAMPAIGN.write_text("[]")
    else:
        field = {"status": "status", "digest": "manifest_sha256", "harness": "harness"}[invalid]
        campaign_state[field] = "invalid"
        campaign.CAMPAIGN.write_text(json.dumps(campaign_state))
    monkeypatch.setattr(campaign, "wait_prerequisites",
                        lambda *_: pytest.fail("invalid campaign launched"))
    with pytest.raises(RuntimeError, match="refusing to start"):
        campaign.run("5090")
    assert not campaign.RESULTS.exists()


@pytest.mark.parametrize("group, expected_status", [("4090", "active"), ("5090", "complete")])
def test_only_final_controller_records_durable_completion(
        group, expected_status, campaign_state, monkeypatch):
    campaign_state["status"] = "active"
    campaign.CAMPAIGN.write_text(json.dumps(campaign_state))
    monkeypatch.setattr(campaign, "tasks", lambda: [])
    monkeypatch.setattr(campaign, "wait_prerequisites", lambda *_: None)
    monkeypatch.setattr(campaign, "winner", lambda: "mini-swe-agent")
    monkeypatch.setattr(campaign, "pending", lambda *_: [])
    monkeypatch.setattr(campaign, "pending_for_group", lambda *_: [])
    monkeypatch.setattr(campaign, "result", lambda *_: {})
    monkeypatch.setattr(campaign, "serve_and_run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(campaign, "note", lambda *_args, **_kwargs: None)
    original_read = campaign.read_json
    monkeypatch.setattr(campaign, "read_json", lambda p: original_read(p)
                        if p == campaign.CAMPAIGN else {"stage": "finished"})
    campaign.run(group)
    record = json.loads(campaign.CAMPAIGN.read_text())
    assert record["status"] == expected_status
    if group == "5090":
        assert record["harness"] == "mini-swe-agent"
        assert record["finished_at"]
        assert not campaign.CAMPAIGN.with_suffix(".json.tmp").exists()
