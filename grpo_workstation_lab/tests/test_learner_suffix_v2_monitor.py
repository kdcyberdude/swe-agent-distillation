"""CPU-only worker-query race and fail-closed controls for the separate V2 monitor."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ORCH = Path(__file__).resolve().parents[1] / "orchestration"
sys.path.insert(0, str(ORCH))
import learner_suffix_v2_monitor as monitor


def write_phase(tmp_path, rank, label, invocation="a" * 32, *, marker=True,
                score=True, scores=None, worker=None, variant_sha="v" * 64,
                manifest_sha="m" * 64):
    worker = worker or {"pid": 100 + rank, "start_ticks": 200 + rank}
    scores = [0.0] * 92 if scores is None else scores
    if score:
        monitor.atomic_new(tmp_path / f"phase_scores_rank_{rank}_{label}.json", {
            "schema_version": 1, "experiment_id": "LEARNERSUFFIXV2",
            "rank": rank, "label": label, "manifest_sha256": manifest_sha,
            "variant_id_sha256": variant_sha, "gpu_uuid": monitor.GPU_UUIDS[rank],
            "pid": worker["pid"], "start_ticks": worker["start_ticks"],
            "invocation_id": invocation, "scores": scores,
            "score_array_sha256": monitor.ids_sha(scores), "monotonic_ns": 100})
    if marker:
        monitor.atomic_new(tmp_path / f"phase_rank_{rank}_after_{label}.json", {
            "schema_version": 1, "experiment_id": "LEARNERSUFFIXV2",
            "rank": rank, "phase": f"after_{label}", "manifest_sha256": manifest_sha,
            "variant_id_sha256": variant_sha, "gpu_uuid": monitor.GPU_UUIDS[rank],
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


def test_partial_score_artifact_is_not_a_completed_phase(tmp_path):
    hashes = {label: "v" * 64 for label in ("A", "B", "B_repeat", "C")}
    path, worker = write_phase(tmp_path, 0, "A", marker=False)
    assert monitor.phase_row(path, 0, "after_A", "m" * 64, worker,
                             hashes, "a" * 32) is None
    path, worker = write_phase(tmp_path, 0, "B", marker=False)
    assert monitor.phase_row(path, 0, "after_B", "m" * 64, worker,
                             hashes, "a" * 32) is None


def test_phase_marker_without_score_receipt_fails_closed(tmp_path):
    hashes = {"A": "v" * 64}
    path, worker = write_phase(tmp_path, 0, "A", score=False)
    with pytest.raises(RuntimeError, match="lacks durable score"):
        monitor.phase_row(path, 0, "after_A", "m" * 64, worker,
                          hashes, "a" * 32)


def test_corrupt_score_array_or_hash_fails_closed(tmp_path):
    hashes = {"B": "v" * 64}
    path, worker = write_phase(tmp_path, 0, "B")
    score_path = tmp_path / "phase_scores_rank_0_B.json"
    row = json.loads(score_path.read_text())
    row["scores"][7] = 0.25
    score_path.write_text(json.dumps(row))
    with pytest.raises(RuntimeError, match="score identity/hash"):
        monitor.phase_row(path, 0, "after_B", "m" * 64, worker,
                          hashes, "a" * 32)
    row["score_array_sha256"] = monitor.ids_sha(row["scores"])
    score_path.write_text(json.dumps(row))
    with pytest.raises(RuntimeError, match="marker lacks preceding bound scores"):
        monitor.phase_row(path, 0, "after_B", "m" * 64, worker,
                          hashes, "a" * 32)


@pytest.mark.parametrize("changed", ["invocation_id", "pid", "start_ticks", "gpu_uuid",
                                     "rank", "label", "variant_id_sha256",
                                     "manifest_sha256"])
def test_score_receipt_changed_binding_fails_closed(tmp_path, changed):
    hashes = {"C": "v" * 64}
    path, worker = write_phase(tmp_path, 0, "C")
    score_path = tmp_path / "phase_scores_rank_0_C.json"
    row = json.loads(score_path.read_text())
    row[changed] = "changed" if isinstance(row[changed], str) else row[changed] + 1
    score_path.write_text(json.dumps(row))
    with pytest.raises(RuntimeError, match="score identity/hash"):
        monitor.phase_row(path, 0, "after_C", "m" * 64, worker,
                          hashes, "a" * 32)


def test_score_receipt_must_precede_marker_monotonically(tmp_path):
    hashes = {"A": "v" * 64}
    path, worker = write_phase(tmp_path, 0, "A")
    score_path = tmp_path / "phase_scores_rank_0_A.json"
    row = json.loads(score_path.read_text())
    row["monotonic_ns"] = 101
    score_path.write_text(json.dumps(row))
    with pytest.raises(RuntimeError, match="marker lacks preceding bound scores"):
        monitor.phase_row(path, 0, "after_A", "m" * 64, worker,
                          hashes, "a" * 32)


def test_terminal_result_requires_every_bound_score_file(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "OUT", tmp_path)
    labels = ("A", "B", "B_repeat", "C")
    variant_ids = {label: [1] for label in labels}
    hashes = {label: monitor.ids_sha(ids) for label, ids in variant_ids.items()}
    manifest = {"variant_id_sha256": hashes}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    manifest_sha = monitor.sha(tmp_path / "manifest.json")
    invocation = "a" * 32
    unit = {"invocation_id": invocation, "main_pid": 900,
            "main_start_ticks": 800, "cgroup": "/owned"}
    workers = prior_workers()
    worker_receipt = {"workers": workers, **unit}
    scores = {label: [0.0] * 92 for label in labels}
    masks = {label: {
        kind: [{"query_position": 1301 + j, "future_allowed_count": 0,
                "row_sha256_kind": ("observed_tensor_row" if kind == "sliding_attention"
                                    else "inferred_from_observed_is_causal_not_tensor")}
               for j in range(92)]
        for kind in ("sliding_attention", "full_attention")}
        for label in labels}
    gathered = []
    for rank, uuid in enumerate(monitor.GPU_UUIDS):
        worker = workers[uuid][0]
        monitor.atomic_new(tmp_path / f"phase_rank_{rank}_after_load.json", {
            "schema_version": 1, "experiment_id": "LEARNERSUFFIXV2",
            "rank": rank, "phase": "after_load", "manifest_sha256": manifest_sha,
            "gpu_uuid": uuid, "pid": worker["pid"],
            "start_ticks": worker["start_ticks"], "invocation_id": invocation,
            "variant_id_sha256": None, "score_array_sha256": None,
            "monotonic_ns": 1})
        for label in labels:
            write_phase(tmp_path, rank, label, invocation, worker=worker,
                        variant_sha=hashes[label], manifest_sha=manifest_sha)
        report = {"id": "LEARNERSUFFIXV2", "rank": rank,
                  "manifest_sha256": manifest_sha, "rank_identity": {"gpu_uuid": uuid},
                  "optimizer_step": False, "qualified_for_optimizer": False,
                  "scores": scores,
                  "score_array_sha256": {label: monitor.ids_sha(values)
                                         for label, values in scores.items()},
                  "variant_id_sha256": hashes, "variant_ids": variant_ids,
                  "comparison": {"branch": "repeat_unstable"}, "mask_rows": masks}
        path = tmp_path / f"rank_{rank}.json"
        monitor.atomic_new(path, report)
        gathered.append({"rank": rank, "report_sha256": monitor.sha(path),
                         "branch": "repeat_unstable"})
    monitor.atomic_new(tmp_path / "result.json", {
        "id": "LEARNERSUFFIXV2", "manifest_sha256": manifest_sha,
        "ranks": gathered, "optimizer_step": False,
        "qualified_for_optimizer": False, "v3_parity_gate": "still_failed_unchanged"})
    assert monitor.valid_terminal_result(manifest, unit, worker_receipt) is True
    (tmp_path / "phase_scores_rank_5_C.json").unlink()
    assert monitor.valid_terminal_result(manifest, unit, worker_receipt) is False
