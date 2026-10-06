"""CPU fixtures for all-PP native finish, boot identity, and post-join monitor."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
sys.path.insert(0, str(LAB / "orchestration"))
import vllm30_v2_activation_v4 as activation
import vllm30_v2_resident_hook_v4 as hook
import vllm30_v2_natural3_live_witness_v1 as witness
import vllm30_v2_natural3_monitor_v1 as monitor


def save(path: Path, row: dict) -> str:
    path.write_text(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    path.chmod(0o600)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(tmp_path: Path):
    resident = tmp_path / "resident"
    resident.mkdir(mode=0o700)
    native = "internal-native-id-17"
    token_hash = hashlib.sha256(native.encode()).hexdigest()
    workers = []
    requests = []
    for rank in range(3):
        pid = 200 + rank
        selected = [{"sha256": str(rank) * 64, "requires_grad": True}]
        samples = {"packed": {"sample_sha256": "a" * 64},
                   "scale": {"sample_sha256": "b" * 64}}
        worker = {"pp_rank": rank, "pid": pid, "boot_id": f"boot-{rank}",
                  "resident_sha256": str(rank) * 64,
                  "selected_tensors": selected, "quant_samples": samples}
        request = {"pp_rank": rank, "pid": pid,
                   "receipt_sha256": str(rank + 3) * 64,
                   "time_ns": 1000 + rank,
                   "native_request_id": native}
        workers.append(worker)
        requests.append(request)
        save(resident / f"post-request-pp{rank}-{pid}-{token_hash}.json", {
            "schema_version": 1, "event": "selected_base_unchanged_after_native_finish",
            "pp_rank": rank, "pid": pid, "boot_id": worker["boot_id"],
            "invocation_id": "same-invocation", "native_request_id": native,
            "time_ns": 2000 + rank,
            "policy_version": "base", "loaded_lora_adapter_ids": [],
            "selected_base_identity_unchanged": True,
            "resident_receipt_sha256": worker["resident_sha256"],
            "request_receipt_sha256": request["receipt_sha256"],
            "selected_tensors": selected, "quant_samples": samples})
    now = {"invocation_id": "same-invocation", "workers": workers}
    return resident, now, requests, native


def test_hook_boot_id_matches_import_overlay():
    assert hook._boot_id() == activation.BOOT_ID


def test_three_exact_native_finish_receipts_pass(tmp_path):
    resident, now, requests, native = fixture(tmp_path)
    rows = witness.verify_all_pp_native_finish(resident_dir=resident, now=now,
                                                requests=requests, native=native)
    assert [row["pp_rank"] for row in rows] == [0, 1, 2]


@pytest.mark.parametrize("fault", ["missing", "duplicate", "foreign_id", "drift", "stale", "mode"])
def test_missing_extra_foreign_or_changed_finish_fails(tmp_path, fault):
    resident, now, requests, native = fixture(tmp_path)
    paths = sorted(resident.glob("post-request-*.json"))
    if fault == "missing":
        paths[1].unlink()
    elif fault == "duplicate":
        save(resident / "post-request-pp9-999-other.json", {"bad": True})
    else:
        target = paths[1]
        row = json.loads(target.read_text())
        if fault == "foreign_id":
            row["native_request_id"] = "other-native-id"
        elif fault == "drift":
            row["selected_tensors"][0]["sha256"] = "x" * 64
        elif fault == "stale":
            row["time_ns"] = 1
        else:
            target.chmod(0o644)
        if fault != "mode":
            save(target, row)
    with pytest.raises(ValueError):
        witness.verify_all_pp_native_finish(resident_dir=resident, now=now,
                                            requests=requests, native=native)


def post_monitor_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    class HealthySystem:
        def __init__(self):
            self.health_calls = 0
            self.free_calls = 0
        def health(self, cgroup):
            self.health_calls += 1
            return None

        def free_and_processes(self, cgroup):
            self.free_calls += 1
            return {0: 4096, 1: 4096, 5: 4096}, {}

    instance = monitor.Monitor(system=HealthySystem())
    instance.receipts = tmp_path / "monitor_receipts"
    instance.receipts.mkdir(mode=0o700)
    instance.binding = ("same-invocation", "/owned", 100, 50)
    stopped = []
    instance.stop = stopped.append
    join_sha = save(tmp_path / "natural_join.json", {"one": "joined"})
    expected = [str(monitor.LAB.parent / "benchmarks/.venv/bin/python"),
                str(monitor.LAB / "adapters/vllm30_v2_natural3_live_witness_v1.py"),
                "--phase", "post", "--before", str(tmp_path / "pre_request_attestation.json"),
                "--output", str(tmp_path / "post_request_attestation.json")]
    save(tmp_path / "live_gates_plan.json", {"id": "VLLM30V2NATURAL3",
                                              "post_command": expected})
    return instance, stopped, join_sha, expected


def test_monitor_autoruns_post_witness_and_exact_stops(tmp_path, monkeypatch):
    instance, stopped, join_sha, expected = post_monitor_fixture(tmp_path, monkeypatch)
    calls = []
    class Finished:
        pid = 98765
        returncode = 0

        def __init__(self, argv, **kwargs):
            calls.append(argv)
            save(tmp_path / "post_request_attestation.json", {
                "status": "all_pp_zero_adapter_join_pass", "invocation_id": "same-invocation",
                "natural_join_sha256": join_sha, "all_pp_post_request_unchanged": True,
                "post_request_receipts": [{"pp_rank": rank} for rank in range(3)]})

        def poll(self):
            return 0

        def communicate(self, timeout):
            return "ok", ""

    monkeypatch.setattr(monitor.subprocess, "Popen", Finished)
    assert instance.post_join_state(invocation="same-invocation", cgroup="/owned") is False
    assert calls == [expected]
    assert stopped == ["all_pp_post_attestation_complete"]


def test_monitor_samples_safety_while_waiting_and_times_out(tmp_path, monkeypatch):
    instance, stopped, _, _ = post_monitor_fixture(tmp_path, monkeypatch)
    clock = [1_000_000_000]
    monkeypatch.setattr(monitor.time, "monotonic_ns", lambda: clock[0])
    monkeypatch.setattr(monitor.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + 31_000_000_000))
    monkeypatch.setattr(monitor.os, "killpg", lambda pid, signal: None)
    class Hung:
        pid = 98765
        def __init__(self, argv, **kwargs):
            pass
        def poll(self):
            return None
        def wait(self, timeout):
            return 0
    monkeypatch.setattr(monitor.subprocess, "Popen", Hung)
    assert instance.post_join_state(invocation="same-invocation", cgroup="/owned") is False
    assert stopped == ["all_pp_post_attestation_30s_timeout"]
    assert instance.system.health_calls >= 1
    assert instance.system.free_calls >= 1


def test_monitor_restart_never_reissues_started_post_probe(tmp_path, monkeypatch):
    instance, stopped, _, _ = post_monitor_fixture(tmp_path, monkeypatch)
    save(instance.receipts / "post_probe_started.json", {"invocation_id": "same-invocation"})
    monkeypatch.setattr(monitor.subprocess, "Popen", lambda *args, **kwargs:
                        pytest.fail("interrupted post probe was relaunched"))
    assert instance.post_join_state(invocation="same-invocation", cgroup="/owned") is False
    assert stopped == ["post_probe_interrupted_without_receipt"]


def test_monitor_exact_stops_on_nonzero_post_witness(tmp_path, monkeypatch):
    instance, stopped, _, _ = post_monitor_fixture(tmp_path, monkeypatch)
    class Failed:
        pid = 98765
        returncode = 7
        def __init__(self, argv, **kwargs):
            pass
        def poll(self):
            return 7
        def communicate(self, timeout):
            return "", "missing all PP finish receipts"
    monkeypatch.setattr(monitor.subprocess, "Popen", Failed)
    assert instance.post_join_state(invocation="same-invocation", cgroup="/owned") is False
    assert stopped == ["all_pp_post_attestation_failed"]
    assert not (tmp_path / "post_request_attestation.json").exists()
