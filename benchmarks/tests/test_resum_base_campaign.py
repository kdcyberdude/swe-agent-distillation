"""Restart and provenance checks for the BF16 base collection controller."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import resum_base_campaign as campaign
from test_resum_collect import write_episode


@pytest.fixture(autouse=True)
def isolated_controller_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "MANIFEST", tmp_path / "controller_manifest.json")


def test_server_manifest_survives_identical_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "SERVER_CONFIG", tmp_path / "base/server_config.json")
    monkeypatch.setattr(campaign, "MANIFEST", tmp_path / "base/controller_manifest.json")
    monkeypatch.setattr(campaign.collect, "RESULTS", tmp_path)
    first = {"started_at": "first", "model_path": "bf16", "gpus": "0,1,5",
             "argv": ["vllm", "--max-model-len", "32768"]}
    campaign.freeze_manifests(first, {"code_sha256": {"example": "fixed"},
                                      "model_checkpoint_sha256": "a" * 64})
    config_bytes = campaign.SERVER_CONFIG.read_bytes()
    collection_bytes = (tmp_path / "base/collection_manifest.json").read_bytes()
    campaign.freeze_manifests({**first, "started_at": "second"},
                              {"code_sha256": {"example": "fixed"},
                               "model_checkpoint_sha256": "a" * 64})
    assert campaign.SERVER_CONFIG.read_bytes() == config_bytes
    assert (tmp_path / "base/collection_manifest.json").read_bytes() == collection_bytes
    with pytest.raises(RuntimeError, match="configuration changed"):
        campaign.freeze_manifests({**first, "gpus": "2,3,4"},
                                  {"code_sha256": {"example": "fixed"},
                                   "model_checkpoint_sha256": "a" * 64})


def test_source_changes_stop_collection_after_manifest(tmp_path, monkeypatch):
    manifest = tmp_path / "controller_manifest.json"
    manifest.write_text(json.dumps({"sources": {"code_sha256": {"runner": "first"}}}))
    monkeypatch.setattr(campaign, "MANIFEST", manifest)
    monkeypatch.setattr(campaign, "source_record",
                        lambda: {"code_sha256": {"runner": "second"}})
    with pytest.raises(RuntimeError, match="changed mid-batch"):
        campaign.assert_sources_frozen()


def test_partial_rollout_has_only_two_infrastructure_attempts(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "STATUS", tmp_path / "status.json")
    job = {"task_id": "rich_3067", "seed": 42, "run_dir": tmp_path / "seed_42"}
    job["run_dir"].mkdir()
    campaign.collect.STOP.clear()
    calls = []

    def failed_collect(_job, **kwargs):
        calls.append(kwargs["retry_partial"])
        (job["run_dir"] / "result.json").write_text(json.dumps({"status": "error"}))
        raise RuntimeError("transient connection failure")

    monkeypatch.setattr(campaign.collect, "collect_one", failed_collect)
    for _ in range(3):
        with pytest.raises(RuntimeError):
            campaign.run_job(job)
    assert calls == [False, True]
    state = json.loads(campaign.STATUS.read_text())
    assert state["jobs"]["rich_3067/seed_42"]["attempts"] == 2


def test_completed_rollout_is_validated_and_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "STATUS", tmp_path / "status.json")
    job = {"task_id": "rich_3067", "seed": 42, "run_dir": tmp_path / "seed_42"}
    job["run_dir"].mkdir()
    (job["run_dir"] / "result.json").write_text(json.dumps({"status": "complete"}))
    monkeypatch.setattr(campaign, "exact_capture", lambda _: None)
    monkeypatch.setattr(campaign.collect, "collect_one",
                        lambda *_args, **_kwargs: pytest.fail("completed rollout reran"))
    campaign.collect.STOP.clear()
    assert campaign.run_job(job)["status"] == "reused"
    assert json.loads(campaign.STATUS.read_text())["jobs"]["rich_3067/seed_42"]["stage"] == "complete"


def test_gpu_release_wait_is_bounded(monkeypatch):
    scans = iter([[{"gpu": 0, "pid": 1}], []])
    monkeypatch.setattr(campaign.resources, "gpu_processes", lambda _: next(scans))
    monkeypatch.setattr(campaign.time, "sleep", lambda _: None)
    campaign.wait_gpus_free(timeout=10)
    monkeypatch.setattr(campaign.resources, "gpu_processes", lambda _: [{"gpu": 0, "pid": 1}])
    clock = iter([0, 1, 2, 3])
    monkeypatch.setattr(campaign.time, "monotonic", lambda: next(clock))
    with pytest.raises(RuntimeError, match="remained"):
        campaign.wait_gpus_free(timeout=1)


@pytest.mark.parametrize("busy_gpu, blocked", [(2, False), (0, True)])
def test_preflight_checks_only_base_gpus(busy_gpu, blocked, monkeypatch):
    monkeypatch.setattr(campaign, "read_json", lambda path: {
        "valid": True, "status": "complete"} if path.name in {"report.json", "status.json"} else {})
    monkeypatch.setattr(campaign, "graded_quality_gate", lambda: None)
    monkeypatch.setattr(campaign, "source_record", lambda: {})
    monkeypatch.setattr(campaign.subprocess, "run", lambda command, **_: SimpleNamespace(
        returncode=0 if command[0] == "docker" else 1))
    monkeypatch.setattr(Path, "is_file", lambda _: True)
    sock = MagicMock()
    sock.__enter__.return_value.connect_ex.return_value = 1
    monkeypatch.setattr(campaign.socket, "socket", lambda: sock)
    checked = []

    def gpu_processes(indices):
        checked.append(indices)
        return [{"gpu": busy_gpu, "pid": 1}] if busy_gpu in indices else []

    monkeypatch.setattr(campaign.resources, "gpu_processes", gpu_processes)
    if blocked:
        with pytest.raises(RuntimeError, match="GPU compute processes block BF16 collection"):
            campaign.preflight()
    else:
        campaign.preflight()
    assert checked == [campaign.GPU_IDS]


def test_warmup_requires_exact_capture_and_context_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "SERVER_CONFIG", tmp_path / "server_config.json")
    campaign.SERVER_CONFIG.write_text("{}")
    job = campaign.collect.jobs("base", tmp_path)[0]
    write_episode(job)
    requests = job["run_dir"] / "context_requests.jsonl"
    request = json.loads(requests.read_text())
    request.update(input_tokens=2, max_tokens=8192)
    requests.write_text(json.dumps(request) + "\n")
    campaign.exact_capture(job)
    request["input_tokens"] = 32768
    requests.write_text(json.dumps(request) + "\n")
    with pytest.raises(RuntimeError, match="exceeds 32k"):
        campaign.exact_capture(job)


def test_graded_quality_gate_requires_reviewed_v1_and_v2(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign.resources, "RESULTS", tmp_path)
    v1 = tmp_path / campaign.GRADED_QUALITY_ID
    v2 = tmp_path / campaign.COMPACTION_V2_ID
    v1.mkdir()
    v2.mkdir()
    with pytest.raises(RuntimeError, match="missing or stale"):
        campaign.graded_quality_gate()
    source = {name: campaign.sha(campaign.ROOT / name) for name in
              ("benchmarks/resum_context.py", "benchmarks/run_one.py")}
    v1_manifest = {"experiment_id": campaign.GRADED_QUALITY_ID, "source_sha256": source}
    v1_report = {"experiment_id": campaign.GRADED_QUALITY_ID, "integrity_valid": False,
                 "episodes": [
                     {"task": "rich_4070", "status": "complete", "resolved": False,
                      "problems": [], "summary_fidelity_audit": [{"source_end": 83}]},
                     {"task": "httpx_3672", "status": "complete", "resolved": True,
                      "problems": ["compaction absent or count mismatch"], "summary_count": 0}]}
    (v1 / "manifest.json").write_text(json.dumps(v1_manifest))
    (v1 / "report.json").write_text(json.dumps(v1_report))
    v2_manifest = {"experiment_id": campaign.COMPACTION_V2_ID,
                   "plan": {"server_context": 32768, "compaction_threshold": 16000,
                            "max_steps": 60, "tasks": ["httpx_3672"]},
                   "source_sha256": source,
                   "parent_sha256": {"manifest.json": campaign.sha(v1 / "manifest.json"),
                                     "report.json": campaign.sha(v1 / "report.json")}}
    v2_report = {"experiment_id": campaign.COMPACTION_V2_ID, "integrity_valid": True,
                 "episodes": [{"task": "httpx_3672", "status": "complete", "resolved": False,
                               "problems": [], "summary_fidelity_audit": [{"source_end": 25}]}]}
    (v2 / "manifest.json").write_text(json.dumps(v2_manifest))
    (v2 / "report.json").write_text(json.dumps(v2_report))
    gate = {"decision": "approve_bf16_base_rollouts",
            "v1_manifest_sha256": campaign.sha(v1 / "manifest.json"),
            "v1_report_sha256": campaign.sha(v1 / "report.json"),
            "v2_manifest_sha256": campaign.sha(v2 / "manifest.json"),
            "v2_report_sha256": campaign.sha(v2 / "report.json"),
            "v1_graded_quality_review": "Both v1 held-out grades reviewed.",
            "v1_rich_fidelity_review": "Rich accepted summary reviewed.",
            "v2_httpx_fidelity_review": "HTTPX accepted summary reviewed."}
    (v2 / "bf16_base_rollout_gate.json").write_text(json.dumps(gate))
    campaign.graded_quality_gate()
    v2_report["episodes"][0]["resolved"] = True
    (v2 / "report.json").write_text(json.dumps(v2_report))
    with pytest.raises(RuntimeError, match="missing or stale"):
        campaign.graded_quality_gate()
