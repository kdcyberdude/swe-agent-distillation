"""CPU-only worker-query race and fail-closed controls for the separate BF16 monitor."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ORCH = Path(__file__).resolve().parents[1] / "orchestration"
sys.path.insert(0, str(ORCH))
import learner_bf16_shape_v1_monitor as monitor


def write_phase(tmp_path, rank, label, invocation="a" * 32, *, marker=True,
                score=True, scores=None, worker=None, variant_sha="v" * 64,
                manifest_sha="m" * 64):
    worker = worker or {"pid": 100 + rank, "start_ticks": 200 + rank}
    scores = [0.0] * 92 if scores is None else scores
    if score:
        monitor.atomic_new(tmp_path / f"phase_scores_rank_{rank}_{label}.json", {
            "schema_version": 1, "experiment_id": "LEARNERBF16SHAPEV1",
            "rank": rank, "label": label, "manifest_sha256": manifest_sha,
            "variant_id_sha256": variant_sha,
            "bf16_reduced_precision_reduction_readback": label.startswith("true_"),
            "gpu_uuid": monitor.GPU_UUIDS[rank],
            "pid": worker["pid"], "start_ticks": worker["start_ticks"],
            "invocation_id": invocation, "scores": scores,
            "score_array_sha256": monitor.ids_sha(scores), "monotonic_ns": 100})
    if marker:
        monitor.atomic_new(tmp_path / f"phase_rank_{rank}_after_{label}.json", {
            "schema_version": 1, "experiment_id": "LEARNERBF16SHAPEV1",
            "rank": rank, "phase": f"after_{label}", "manifest_sha256": manifest_sha,
            "variant_id_sha256": variant_sha,
            "bf16_reduced_precision_reduction_readback": label.startswith("true_"),
            "gpu_uuid": monitor.GPU_UUIDS[rank],
            "pid": worker["pid"], "start_ticks": worker["start_ticks"],
            "invocation_id": invocation, "score_array_sha256": monitor.ids_sha(scores),
            "monotonic_ns": 101})
    return tmp_path / f"phase_rank_{rank}_after_{label}.json", worker


def prior_workers():
    return {uuid: [{"pid": 100 + i, "start_ticks": 200 + i}]
            for i, uuid in enumerate(monitor.GPU_UUIDS)}


def bound_system(outcomes, *, replacement=False, stop_fails=False):
    uid = os.getuid()
    cgroup = f"/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{monitor.UNIT}"
    binding = ("a" * 32, cgroup, (900, 800))

    class FakeSystem:
        calls = 0
        stops = 0
        def properties(self):
            return {"ActiveState": "active",
                    "InvocationID": "b" * 32 if replacement else binding[0],
                    "ControlGroup": cgroup, "MainPID": "900", "NRestarts": "0"}
        def main_identity(self, pid, group, command):
            assert (pid, group, command) == (900, cgroup, monitor.GPU_COMMAND)
            return binding[2]
        def selected_workers(self, group, prior):
            assert group == cgroup and prior == prior_workers()
            self.calls += 1
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        def stop_exact(self, *args):
            assert args == (*binding, monitor.GPU_COMMAND)
            self.stops += 1
            if stop_fails:
                raise RuntimeError("systemctl stop failed")
    return FakeSystem(), binding


def anomaly(branch):
    return monitor.WorkerAnomaly(branch, "raw GPU-A, 100\n", "GPU-A, 100",
                                 monitor.GPU_UUIDS[0], 100, {"proc_exists": False})


def test_known_pid_snapshot_race_recovers_once(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    workers = prior_workers()
    system, binding = bound_system([anomaly("known_proc_missing"),
                                    (workers, "exact second query\n")])
    watcher = monitor.Monitor(system=system, now_ns=lambda: 100)
    watcher.binding = binding
    assert watcher.selected_workers_bound(binding[1], workers) == workers
    assert system.calls == 2 and system.stops == 0
    assert watcher.receipt("worker_anomaly.json")["offending_line"] == "GPU-A, 100"
    assert watcher.receipt("worker_retry.json")["outcome"] == "exact_recovery"


def test_duplicate_known_row_recovers_once(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    workers = prior_workers()
    system, binding = bound_system([anomaly("duplicate_known"), (workers, "exact\n")])
    watcher = monitor.Monitor(system=system, now_ns=lambda: 100)
    watcher.binding = binding
    assert watcher.selected_workers_bound(binding[1], workers) == workers
    assert system.calls == 2


def test_persistent_known_pid_anomaly_stops_owned_unit(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    workers = prior_workers()
    system, binding = bound_system([anomaly("known_proc_missing"),
                                    anomaly("known_proc_missing")])
    watcher = monitor.Monitor(system=system, now_ns=lambda: 100)
    watcher.binding = binding
    watcher.tick = lambda: watcher.selected_workers_bound(binding[1], workers)
    with pytest.raises(monitor.WorkerAnomaly):
        watcher.run()
    assert system.calls == 2 and system.stops == 1
    assert watcher.receipt("worker_retry.json")["outcome"] == "anomaly"
    assert watcher.receipt("stop.json")["status"] == "intent"


def test_foreign_selected_pid_has_no_retry_and_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    workers = prior_workers()
    system, binding = bound_system([anomaly("foreign_cgroup")])
    watcher = monitor.Monitor(system=system, now_ns=lambda: 100)
    watcher.binding = binding
    watcher.tick = lambda: watcher.selected_workers_bound(binding[1], workers)
    with pytest.raises(monitor.WorkerAnomaly):
        watcher.run()
    assert system.calls == 1 and system.stops == 1
    assert watcher.receipt("worker_retry.json") is None


def test_changed_invocation_during_retry_never_stops_replacement(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    workers = prior_workers()
    system, binding = bound_system([anomaly("known_proc_missing")], replacement=True)
    watcher = monitor.Monitor(system=system, now_ns=lambda: 100)
    watcher.binding = binding
    watcher.tick = lambda: watcher.selected_workers_bound(binding[1], workers)
    with pytest.raises(RuntimeError, match="changed during worker retry"):
        watcher.run()
    assert system.calls == 1 and system.stops == 0
    assert watcher.receipt("identity_unverified.json")["stop_attempted"] is False


@pytest.mark.parametrize("failed_receipt", ["worker_anomaly.json", "worker_retry.json"])
def test_worker_receipt_write_failure_stops_owned_unit(tmp_path, monkeypatch, failed_receipt):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    workers = prior_workers()
    system, binding = bound_system([anomaly("known_proc_missing"),
                                    (workers, "exact second query\n")])
    real_atomic_new = monitor.atomic_new
    def fail_anomaly_write(path, row):
        if path.name == failed_receipt:
            raise OSError(28, "No space left on device")
        return real_atomic_new(path, row)
    monkeypatch.setattr(monitor, "atomic_new", fail_anomaly_write)
    watcher = monitor.Monitor(system=system, now_ns=lambda: 100)
    watcher.binding = binding
    watcher.tick = lambda: watcher.selected_workers_bound(binding[1], workers)
    with pytest.raises(OSError, match="No space left"):
        watcher.run()
    assert system.calls == (1 if failed_receipt == "worker_anomaly.json" else 2)
    assert system.stops == 1
    assert watcher.receipt(failed_receipt) is None


def test_parser_distinguishes_known_missing_duplicate_and_foreign(tmp_path, monkeypatch):
    prior = prior_workers()
    rows = "".join(f"{uuid}, {100 + i}\n" for i, uuid in enumerate(monitor.GPU_UUIDS))
    class Result:
        returncode = 0
        stderr = ""
        stdout = rows
    monkeypatch.setattr(monitor.subprocess, "run", lambda *a, **k: Result())
    system = monitor.System(proc_root=tmp_path)
    system.identity = lambda pid, group: None if pid == 100 else pid + 100
    with pytest.raises(monitor.WorkerAnomaly) as caught:
        system.selected_workers("/owned", prior)
    assert caught.value.branch == "known_proc_missing"
    assert caught.value.line == f"{monitor.GPU_UUIDS[0]}, 100"
    assert caught.value.raw == rows
    (tmp_path / "100").mkdir()
    (tmp_path / "100/cgroup").write_text("0::/foreign\n")
    stat_fields = ["0"] * 20
    stat_fields[19] = "12345"
    (tmp_path / "100/stat").write_text("100 (python) " + " ".join(stat_fields))
    with pytest.raises(monitor.WorkerAnomaly) as caught:
        system.selected_workers("/owned", prior)
    assert caught.value.branch == "foreign_cgroup"
    assert caught.value.proc_state["observed_cgroup_lines"] == ["0::/foreign"]
    assert caught.value.proc_state["observed_start_ticks"] == 12345
    system.identity = lambda pid, group: pid + 100
    Result.stdout = rows + f"{monitor.GPU_UUIDS[0]}, 100\n"
    with pytest.raises(monitor.WorkerAnomaly) as caught:
        system.selected_workers("/owned", prior)
    assert caught.value.branch == "duplicate_known"


def test_parser_does_not_retry_known_missing_when_later_row_is_foreign(tmp_path, monkeypatch):
    prior = prior_workers()
    raw = (f"{monitor.GPU_UUIDS[0]}, 100\n"
           f"{monitor.GPU_UUIDS[1]}, 999\n")
    class Result:
        returncode = 0
        stderr = ""
        stdout = raw
    monkeypatch.setattr(monitor.subprocess, "run", lambda *a, **k: Result())
    (tmp_path / "999").mkdir()
    (tmp_path / "999/cgroup").write_text("0::/foreign\n")
    system = monitor.System(proc_root=tmp_path)
    system.identity = lambda pid, group: None
    with pytest.raises(monitor.WorkerAnomaly) as caught:
        system.selected_workers("/owned", prior)
    assert caught.value.branch == "foreign_cgroup"
    assert caught.value.retryable is False


@pytest.mark.parametrize("case,expected", [
    ("changed_start", "worker_map_changed"),
    ("new_pid", "worker_map_changed"),
    ("malformed", "malformed_row"),
])
def test_parser_rejects_changed_or_malformed_worker_snapshot(tmp_path, monkeypatch,
                                                              case, expected):
    prior = prior_workers()
    rows = [f"{uuid}, {100 + i}" for i, uuid in enumerate(monitor.GPU_UUIDS)]
    if case == "new_pid":
        rows[0] = f"{monitor.GPU_UUIDS[0]}, 999"
    if case == "malformed":
        rows[0] = "bad, extra, fields"
    class Result:
        returncode = 0
        stderr = ""
        stdout = "\n".join(rows) + "\n"
    monkeypatch.setattr(monitor.subprocess, "run", lambda *a, **k: Result())
    system = monitor.System(proc_root=tmp_path)
    system.identity = lambda pid, group: (201 if pid == 100 and case == "changed_start"
                                          else pid + 100)
    with pytest.raises(monitor.WorkerAnomaly) as caught:
        system.selected_workers("/owned", prior)
    assert caught.value.branch == expected and caught.value.retryable is False


def test_retry_missing_one_worker_stops_owned_unit(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    workers = prior_workers()
    missing = {uuid: list(rows) for uuid, rows in workers.items()}
    missing[monitor.GPU_UUIDS[5]] = []
    system, binding = bound_system([anomaly("known_proc_missing"), (missing, "missing rank 5\n")])
    watcher = monitor.Monitor(system=system, now_ns=lambda: 100)
    watcher.binding = binding
    watcher.tick = lambda: watcher.selected_workers_bound(binding[1], workers)
    with pytest.raises(RuntimeError, match="reattest all six"):
        watcher.run()
    assert system.calls == 2 and system.stops == 1


def test_preflight_blocks_unpinned_v2_adapter(monkeypatch):
    monkeypatch.setattr(monitor, "GPU_SOURCE_SHA256", None)
    with pytest.raises(RuntimeError, match="not pinned"):
        monitor.verify_frozen_plan()


def test_preflight_accepts_actual_frozen_manifest_schema(tmp_path, monkeypatch):
    source_out = monitor.OUT
    manifest_bytes = (source_out / "manifest.json").read_bytes()
    launch_bytes = (source_out / "launch_manifest.json").read_bytes()
    (tmp_path / "manifest.json").write_bytes(manifest_bytes)
    (tmp_path / "launch_manifest.json").write_bytes(launch_bytes)
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    manifest = json.loads(manifest_bytes)
    launch = json.loads(launch_bytes)
    assert "command" not in manifest
    plan = {
        "manifest_sha256": monitor.sha(tmp_path / "manifest.json"),
        "launch_manifest_sha256": monitor.sha(tmp_path / "launch_manifest.json"),
        "monitor_source_sha256": monitor.sha(monitor.__file__),
        "monitor_test_sha256": monitor.sha(__file__),
        "lease_source_sha256": monitor.sha(monitor.LAB / "orchestration/lease_run.py"),
        "telemetry_source_sha256": monitor.sha(
            monitor.LAB / "orchestration/sample_resource.py"),
        "gpu_systemd_command": monitor.expected_gpu_command(launch),
        "monitor_command": monitor.expected_aux_command("monitor"),
        "telemetry_command": monitor.expected_aux_command("telemetry"),
        "gpu_lease_command": ["/home/kd/anaconda3/bin/python",
            "grpo_workstation_lab/orchestration/lease_run.py",
            "grpo_workstation_lab/experiments/LEARNERBF16SHAPEV1/launch_manifest.json"],
        "sample_interval_seconds": 5, "load_no_progress_seconds": 600,
        "forward_no_progress_seconds": 120, "hard_cap_seconds": 1200,
    }
    (tmp_path / "external_controls_plan.json").write_text(json.dumps(plan))
    assert monitor.verify_frozen_plan() == (manifest, launch, plan)


def test_partial_score_is_valid_progress_but_not_a_phase(tmp_path):
    marker, worker = write_phase(tmp_path, 0, "false_B_repeat", marker=False,
                                 variant_sha="b" * 64)
    assert not marker.exists()
    assert monitor.phase_row(marker, 0, "after_false_B_repeat", "m" * 64,
                             worker, {"B": "b" * 64}, "a" * 32) is None
    write_phase(tmp_path, 0, "false_B_repeat", marker=True, score=False,
                variant_sha="b" * 64)
    assert monitor.phase_row(marker, 0, "after_false_B_repeat", "m" * 64,
                             worker, {"B": "b" * 64}, "a" * 32)["phase"] == \
           "after_false_B_repeat"


def test_marker_without_score_is_rejected(tmp_path):
    marker, worker = write_phase(tmp_path, 0, "true_A", score=False,
                                 variant_sha="a" * 64)
    with pytest.raises(RuntimeError, match="durable score"):
        monitor.phase_row(marker, 0, "after_true_A", "m" * 64, worker,
                          {"A": "a" * 64}, "a" * 32)


def test_wrong_reduction_flag_readback_is_rejected(tmp_path):
    marker, worker = write_phase(tmp_path, 0, "false_A", variant_sha="a" * 64)
    row = json.loads(marker.read_text())
    row["bf16_reduced_precision_reduction_readback"] = True
    marker.write_text(json.dumps(row))
    with pytest.raises(RuntimeError, match="Phase receipt identity"):
        monitor.phase_row(marker, 0, "after_false_A", "m" * 64, worker,
                          {"A": "a" * 64}, "a" * 32)


def test_terminal_without_result_never_passes(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    unit = {"invocation_id": "a" * 32, "main_pid": 900,
            "main_start_ticks": 800, "cgroup": "/exact"}
    workers = {"workers": prior_workers(), **unit}
    assert monitor.valid_terminal_result({"base_sha256": "b"}, unit, workers) is False


def test_unexpected_exception_stops_only_exact_bound_unit(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    system, binding = bound_system([])
    watcher = monitor.Monitor(system=system, now_ns=lambda: 100)
    watcher.binding = binding
    watcher.tick = lambda: (_ for _ in ()).throw(ValueError("injected monitor failure"))
    with pytest.raises(ValueError, match="injected"):
        watcher.run()
    assert system.stops == 1
    assert watcher.receipt("stop.json")["reason"] == "unexpected_monitor_exception"
    assert watcher.receipt("stopped.json")["invocation_id"] == binding[0]


def test_terminal_result_requires_five_bound_scores_and_six_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    labels = monitor.LABELS
    hashes = {"A": "a" * 64, "B": "b" * 64}
    manifest = {"variant_id_sha256": hashes, "base_sha256": "base"}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    manifest_sha = monitor.sha(tmp_path / "manifest.json")
    invocation = "a" * 32
    unit = {"invocation_id": invocation, "main_pid": 900,
            "main_start_ticks": 800, "cgroup": "/owned"}
    workers = prior_workers()
    worker_receipt = {"workers": workers, **unit}
    gathered = []
    for rank, uuid in enumerate(monitor.GPU_UUIDS):
        worker = workers[uuid][0]
        monitor.atomic_new(tmp_path / f"phase_rank_{rank}_after_load.json", {
            "schema_version": 1, "experiment_id": "LEARNERBF16SHAPEV1",
            "rank": rank, "phase": "after_load", "manifest_sha256": manifest_sha,
            "gpu_uuid": uuid, "pid": worker["pid"], "start_ticks": worker["start_ticks"],
            "invocation_id": invocation, "monotonic_ns": 1})
        scores = {}
        for label in labels:
            scores[label] = [float(rank)] * 92
            write_phase(tmp_path, rank, label, invocation, worker=worker,
                        scores=scores[label], variant_sha=hashes["B" if
                        label.endswith("B_repeat") else label[-1]],
                        manifest_sha=manifest_sha)
        comparison = {"interpretation": "reduction_flag_not_decisive",
                      "v3_parity_gate": "still_failed_unchanged",
                      "baseline_true_reproduced": True,
                      "mask_relations": {"true_matches_v2": True,
                                         "false_matches_true_and_repeat": True},
                      "false_repeat_max_abs_nats": 0.0,
                      "within_mode_A_minus_B": {"true": [0.0] * 92,
                                                "false": [0.0] * 92}}
        report = {"id": "LEARNERBF16SHAPEV1", "rank": rank,
                  "manifest_sha256": manifest_sha, "rank_identity": {"gpu_uuid": uuid},
                  "base_sha256": "base", "optimizer_step": False,
                  "qualified_for_optimizer": False, "attention_backend": "math_sdpa",
                  "initial_bf16_flag": True, "final_bf16_flag": True,
                  "score_array_sha256": {label: monitor.ids_sha(values)
                                         for label, values in scores.items()},
                  "mask_rows_sha256": {label: "x" * 64 for label in labels},
                  "variant_id_sha256": hashes, "comparison": comparison}
        path = tmp_path / f"rank_{rank}.json"
        monitor.atomic_new(path, report)
        gathered.append({"rank": rank, "report_sha256": monitor.sha(path),
                         "baseline_reproduced": True,
                         "baseline_scores_reproduced": True,
                         "baseline_masks_reproduced": True,
                         "false_masks_match": True,
                         "false_repeat_stable": True,
                         "within_mode_A_minus_B": comparison["within_mode_A_minus_B"],
                         "scores": scores})
    monitor.atomic_new(tmp_path / "result.json", {
        "id": "LEARNERBF16SHAPEV1", "manifest_sha256": manifest_sha,
        "ranks": gathered, "optimizer_step": False,
        "qualified_for_optimizer": False,
        "all_rank_true_baseline_reproduced": True,
        "all_rank_false_repeat_stable": True,
        "all_rank_false_masks_match": True,
        "cross_rank_interpretation_allowed": True,
        "cross_architecture": monitor.expected_cross_architecture(gathered),
        "v3_parity_gate": "still_failed_unchanged"})
    assert monitor.valid_terminal_result(manifest, unit, worker_receipt) is True
    (tmp_path / "phase_scores_rank_5_false_B_repeat.json").unlink()
    assert monitor.valid_terminal_result(manifest, unit, worker_receipt) is False
    (tmp_path / "result.json").unlink()
    assert monitor.valid_terminal_result(manifest, unit, worker_receipt) is False
