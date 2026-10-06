"""CPU-only NATURAL2 promotion and autonomous cutoff fault tests."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "orchestration"))
import vllm30_v2_natural2_promotion_v1 as promotion
import vllm30_v2_natural2_monitor_v1 as monitor
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import vllm30_v2_natural2_actor_v1 as actor


def save(path: Path, row: dict) -> str:
    path.write_text(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    path.chmod(0o600)
    return promotion._sha(path.read_bytes())


def fixture(tmp_path: Path):
    (tmp_path / "resident").mkdir()
    (tmp_path / "monitor_receipts").mkdir()
    workers = {}
    rows = []
    for rank, uuid in enumerate(promotion.UUIDS):
        pid = 200 + rank
        boot = f"{rank + 1:016x}"
        sha = save(tmp_path / "resident" / f"resident-pp{rank}-{pid}.json", {
            "pid": pid, "pp_rank": rank, "invocation_id": "invocation",
            "boot_id": boot, "loaded_lora_adapter_ids": [], "policy_version": "base"})
        workers[uuid] = [{"pid": pid, "start_ticks": 1000 + rank}]
        rows.append({"pp_rank": rank, "gpu_uuid": uuid, "pid": pid,
                     "start_ticks": 1000 + rank, "boot_id": boot,
                     "resident_sha256": sha})
    save(tmp_path / "pre_request_attestation.json", {
        "status": "live_selected_resident_identity_pass", "phase": "pre_request",
        "unit": promotion.UNIT, "invocation_id": "invocation",
        "main_pid": 100, "main_start_ticks": 500, "workers": rows})
    return workers


def eligible(tmp_path: Path, workers, elapsed=100):
    return promotion.eligible(invocation="invocation", main_pid=100,
                              main_start_ticks=500, elapsed_seconds=elapsed,
                              workers=workers, out=tmp_path)


def test_create_only_promotion_binds_all_three(tmp_path):
    workers = fixture(tmp_path)
    row = eligible(tmp_path, workers)
    promotion.write_promotion(row, out=tmp_path)
    assert promotion.verify_promotion(invocation="invocation", main_pid=100,
                                      main_start_ticks=500, workers=workers,
                                      out=tmp_path) == row
    with pytest.raises(FileExistsError):
        promotion.write_promotion(row, out=tmp_path)


def test_wrong_rank_guard_failure_and_deadline_rejected(tmp_path):
    workers = fixture(tmp_path)
    workers[promotion.UUIDS[1]][0]["pid"] = 999
    with pytest.raises(ValueError, match="rank/GPU/start"):
        eligible(tmp_path, workers)
    workers[promotion.UUIDS[1]][0]["pid"] = 201
    save(tmp_path / "resident/guard-failure-pp1-201.json", {"guard": "quant_config_class"})
    with pytest.raises(ValueError, match="guard failure"):
        eligible(tmp_path, workers)
    (tmp_path / "resident/guard-failure-pp1-201.json").unlink()
    with pytest.raises(ValueError, match="deadline"):
        eligible(tmp_path, workers, elapsed=301)


def test_monitor_stops_on_guard_failure_or_300s_cutoff(tmp_path, monkeypatch):
    workers = fixture(tmp_path)
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    instance = monitor.Monitor(system=object())
    stopped = []
    instance.stop = stopped.append
    save(tmp_path / "resident/guard-failure-pp0-200.json", {"guard": "outer_model_class"})
    assert instance.promote_if_ready(elapsed=10, invocation="invocation", pid=100,
                                     start=500, workers=workers) is False
    assert stopped == ["resident_guard_failure"]
    (tmp_path / "resident/guard-failure-pp0-200.json").unlink()
    assert instance.promote_if_ready(elapsed=301, invocation="invocation", pid=100,
                                     start=500, workers=workers) is False
    assert stopped[-1] == "resident_readiness_300s_timeout"


def test_promotion_tamper_is_rejected(tmp_path):
    workers = fixture(tmp_path)
    row = eligible(tmp_path, workers)
    row["workers"][0]["resident_sha256"] = "0" * 64
    promotion.write_promotion(row, out=tmp_path)
    with pytest.raises(ValueError, match="changed after creation"):
        promotion.verify_promotion(invocation="invocation", main_pid=100,
                                   main_start_ticks=500, workers=workers,
                                   out=tmp_path)


def test_actor_start_rechecks_actual_process_and_deadline():
    uid = os.getuid()
    server_cgroup = (f"/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/"
                     f"{actor.SERVER_UNIT}")
    actor_cgroup = (f"/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/"
                    f"{actor.ACTOR_UNIT}")
    admission = {"status": "pre_actor_admitted", "experiment_id": "VLLM30V2NATURAL2",
                 "server_invocation_id": "server-inv", "server_main_pid": 100,
                 "server_main_start_ticks": 1000, "elapsed_server_seconds": 490}
    server = {"ActiveState": "active", "InvocationID": "server-inv",
              "ControlGroup": server_cgroup, "MainPID": "100"}
    actor_unit = {"ActiveState": "active", "InvocationID": "actor-inv",
                  "ControlGroup": actor_cgroup, "MainPID": "200"}
    kwargs = dict(admission=admission, server=server, actor=actor_unit,
                  server_start_ticks=1000, actor_pid=200,
                  actor_cgroup_lines=[f"0::{actor_cgroup}"],
                  monotonic_now=1000 / os.sysconf("SC_CLK_TCK") + 499)
    assert actor.actor_start_guard(**kwargs)["elapsed_server_seconds"] == 499
    with pytest.raises(ValueError, match="deadline"):
        actor.actor_start_guard(**(kwargs | {"monotonic_now":
                                    1000 / os.sysconf("SC_CLK_TCK") + 501}))
    with pytest.raises(ValueError, match="identity"):
        actor.actor_start_guard(**(kwargs | {"actor_pid": 201}))


def test_monitor_stops_without_actual_actor_start(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    instance = monitor.Monitor(system=object())
    stopped = []
    instance.stop = stopped.append
    save(tmp_path / "resident_promotion.json", {"event": "all_pp_resident_promoted"})
    save(tmp_path / "actor_admission.json", {
        "status": "pre_actor_admitted", "server_invocation_id": "invocation",
        "server_main_pid": 100, "server_main_start_ticks": 500,
        "elapsed_server_seconds": 450})
    assert instance.actor_start_state(elapsed=479, invocation="invocation",
                                      pid=100, start=500)
    assert not instance.actor_start_state(elapsed=481, invocation="invocation",
                                          pid=100, start=500)
    assert stopped == ["actor_start_grace_or_500s_timeout"]
    stopped.clear()
    assert not instance.actor_start_state(elapsed=501, invocation="invocation",
                                          pid=100, start=500)
    assert stopped == ["actor_start_grace_or_500s_timeout"]


def test_monitor_rejects_actor_start_receipt_with_foreign_admission(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    instance = monitor.Monitor(system=object())
    save(tmp_path / "resident_promotion.json", {"event": "all_pp_resident_promoted"})
    admission_sha = save(tmp_path / "actor_admission.json", {
        "status": "pre_actor_admitted", "server_invocation_id": "invocation",
        "server_main_pid": 100, "server_main_start_ticks": 500,
        "elapsed_server_seconds": 450})
    save(tmp_path / "actor_start.json", {
        "event": "actor_started_before_500s", "experiment_id": "VLLM30V2NATURAL2",
        "unit": actor.ACTOR_UNIT, "server_unit": actor.SERVER_UNIT,
        "server_invocation_id": "foreign", "server_main_pid": 100,
        "server_main_start_ticks": 500, "actor_admission_sha256": admission_sha,
        "elapsed_server_seconds": 451, "actor_pid": 200})
    with pytest.raises(ValueError, match="binding"):
        instance.actor_start_state(elapsed=452, invocation="invocation", pid=100, start=500)


def test_monitor_stops_actor_terminal_without_join(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    instance = monitor.Monitor(system=object())
    stopped = []
    instance.stop = stopped.append
    save(tmp_path / "actor_start.json", {"actor_invocation_id": "actor-inv"})
    monkeypatch.setattr(monitor.subprocess, "check_output", lambda *args, **kwargs:
                        "ActiveState=inactive\nInvocationID=actor-inv\n")
    assert instance.actor_terminal_state() is False
    assert stopped == ["actor_terminated_without_join"]
    stopped.clear()
    save(tmp_path / "natural_join.json", {"result": "ready-for-post-attestation"})
    assert instance.actor_terminal_state() is True
    assert stopped == []
