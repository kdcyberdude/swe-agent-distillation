"""CPU-only queue tests; fake GPU sensing and real flock/process lifetimes."""
from contextlib import contextmanager
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("local_gpu_queue", Path(__file__).with_name("gpu_queue.py"))
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


def _hold(lab, connection):
    with queue.reservation(lab, [0]):
        connection.send("held")
        connection.recv()


@contextmanager
def held(lab):
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_hold, args=(lab, child))
    process.start()
    child.close()
    assert parent.poll(5) and parent.recv() == "held"
    try:
        yield
    finally:
        parent.send("release")
        process.join(5)
        parent.close()
        assert process.exitcode == 0


@pytest.fixture
def setup(tmp_path, monkeypatch):
    scripts, lab, output = tmp_path / "benchmarks/training_perf", tmp_path / "lab", tmp_path / "queue"
    scripts.mkdir(parents=True)
    lab.mkdir()
    (lab / "state.json").write_text('{"active_lab_jobs":[]}')
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    monkeypatch.setattr(queue, "SCRIPTS", scripts)
    script = scripts / "worker.py"
    script.write_text("import time\ntime.sleep(.05)\n")
    snapshot = {"gpus": {i: {"uuid": queue.UUIDS[i], "utilization": 0, "memory_mib": 18, "owners": []} for i in range(6)}, "active_lab_jobs": []}
    dispatcher = queue.Dispatcher(output, lab, sensor=lambda _: snapshot, debounce=0)
    def job(label, kind="cpu", gpus=None, text=None, timeout=5, ram=.25, cpu=1, worker_threads=None):
        if text is not None:
            target = scripts / f"{label}.py"
            target.write_text(text)
        else:
            target = script
        value = {"label": label, "kind": kind, "gpus": gpus or [], "command": [sys.executable, str(target)],
            "cpu_threads": cpu, "max_ram_gib": ram, "timeout_seconds": timeout,
            "decision": "CPU-only test of queue admission", "source_sha256": {str(target): queue.sha(target)}}
        if worker_threads is not None:
            value["worker_threads"] = worker_threads
        queue.enqueue(output, value)
        return value
    yield dispatcher, job, snapshot, script
    for label in list(dispatcher.running):
        dispatcher.finish(label, "test_cleanup")


def events(dispatcher):
    return [json.loads(line) for line in (dispatcher.queue / "events.jsonl").read_text().splitlines()]


def complete(dispatcher):
    deadline = time.monotonic() + 5
    while dispatcher.running and time.monotonic() < deadline:
        time.sleep(.02)
        dispatcher.tick(dispatch=False)
    assert not dispatcher.running


def test_zero_utilization_with_cross_process_lease_is_not_free(setup, monkeypatch):
    dispatcher, job, snapshot, _ = setup
    now = [10.]
    monkeypatch.setattr(queue, "time", SimpleNamespace(monotonic=lambda: now[0]))
    with held(dispatcher.lab):
        dispatcher.tick(dispatch=False)
        assert json.loads((dispatcher.queue / "status.json").read_text())["gpus"]["0"]["reason"] == "lease_reserved"
        now[0] = 60
        dispatcher.tick(dispatch=False)
        assert json.loads((dispatcher.queue / "status.json").read_text())["gpus"]["0"]["underutilized_reserved"]
        count = len(events(dispatcher))
        dispatcher.tick(dispatch=False)
        assert len(events(dispatcher)) == count
    dispatcher.tick(dispatch=False)
    assert json.loads((dispatcher.queue / "status.json").read_text())["gpus"]["0"]["reason"] == "free"


def test_compute_owner_and_legacy_registration_block_even_when_idle(setup):
    dispatcher, job, snapshot, _ = setup
    snapshot["gpus"][1]["owners"] = [{"pid": 99, "type": "C"}]
    job("owned", "diagnostic", [1])
    dispatcher.tick()
    assert not dispatcher.running
    assert json.loads((dispatcher.queue / "status.json").read_text())["gpus"]["1"]["reason"] == "compute_owned"
    snapshot["active_lab_jobs"] = [{"id": "historical-but-unreconciled"}]
    job("cpu_wait")
    dispatcher.tick()
    assert not dispatcher.running


def test_gpu6_excluded_by_index_and_uuid_and_sensor_failure_pauses(setup, monkeypatch):
    dispatcher, job, snapshot, _ = setup
    value = job("good")
    value.update(kind="diagnostic", gpus=[6])
    with pytest.raises(ValueError, match="GPUs0–5"):
        queue.validate(value)
    gpu_xml = ''.join(f'<gpu><uuid>{uuid}</uuid><utilization><gpu_util>0 %</gpu_util></utilization><fb_memory_usage><used>18 MiB</used></fb_memory_usage><processes/></gpu>' for uuid in [*queue.UUIDS, queue.EXCLUDED_UUID])
    monkeypatch.setattr(queue.subprocess, "check_output", lambda *a, **k: f"<nvidia_smi_log>{gpu_xml}</nvidia_smi_log>")
    assert set(queue.sample(dispatcher.lab)["gpus"]) == set(range(6))
    dispatcher.sensor = lambda _: (_ for _ in ()).throw(RuntimeError("sensor unavailable"))
    dispatcher.tick()
    dispatcher.tick()
    assert not dispatcher.running and len(events(dispatcher)) == 1
    assert "sensor unavailable" in json.loads((dispatcher.queue / "status.json").read_text())["sensing_error"]


def test_debounce_and_goal_pause(setup, monkeypatch):
    dispatcher, job, snapshot, _ = setup
    now = [0.]
    monkeypatch.setattr(queue, "time", SimpleNamespace(monotonic=lambda: now[0]))
    dispatcher.debounce = 10
    dispatcher.tick(dispatch=False)
    assert json.loads((dispatcher.queue / "status.json").read_text())["gpus"]["0"]["reason"] == "debouncing"
    now[0] = 11
    dispatcher.tick(dispatch=False)
    assert json.loads((dispatcher.queue / "status.json").read_text())["gpus"]["0"]["reason"] == "free"
    (dispatcher.queue / "GOAL_INACTIVE").touch()
    dispatcher.tick()
    assert json.loads((dispatcher.queue / "status.json").read_text())["paused"]


def test_disjoint_jobs_release_reservations_and_record_environment(setup, monkeypatch):
    dispatcher, job, snapshot, _ = setup
    for key in ("TMPDIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
        monkeypatch.delenv(key, raising=False)
    job("left", "diagnostic", [0])
    job("right", "diagnostic", [1])
    job("overlap", "diagnostic", [0])
    dispatcher.tick()
    assert set(dispatcher.running) == {"left", "right"}
    complete(dispatcher)
    with queue.reservation(dispatcher.lab, [0, 1]):
        pass
    launch = json.loads((dispatcher.queue / "jobs/left/launch.json").read_text())
    assert launch["environment"]["CUDA_VISIBLE_DEVICES"] == queue.UUIDS[0]
    assert launch["environment"]["NCCL_P2P_LEVEL"] == "SYS"
    for key, relative in (("TMPDIR", "tmp"), ("TORCHINDUCTOR_CACHE_DIR", "cache/torchinductor"),
                          ("TRITON_CACHE_DIR", "cache/triton"), ("CUDA_CACHE_PATH", "cache/cuda")):
        expected = dispatcher.queue / "jobs/left" / relative
        assert launch["environment"][key] == str(expected)
        assert expected.is_dir()
    assert launch["uuids"] == [queue.UUIDS[0]] and launch["boot_id"]
    assert [event["event"] for event in events(dispatcher)].count("job_finished") == 2


def test_performance_barrier_waits_for_external_lease_and_blocks_later_probe(setup):
    dispatcher, job, snapshot, _ = setup
    job("exclusive", "performance", list(range(6)))
    job("later", "diagnostic", [1])
    with held(dispatcher.lab):
        dispatcher.tick()
        assert not dispatcher.running
    dispatcher.tick()
    assert set(dispatcher.running) == {"exclusive"}
    complete(dispatcher)
    dispatcher.tick()
    assert set(dispatcher.running) == {"later"}
    complete(dispatcher)


def test_source_change_and_nonfinite_request_rejected(setup):
    dispatcher, job, snapshot, script = setup
    value = job("changed")
    script.write_text("raise RuntimeError('changed')\n")
    dispatcher.tick()
    assert not dispatcher.running
    assert json.loads((dispatcher.queue / "jobs/changed/receipt.json").read_text())["reason"] == "rejected"
    value["max_ram_gib"] = float("nan")
    with pytest.raises(ValueError, match="RAM"):
        queue.validate(value)


def test_malformed_and_historical_ready_files_do_not_crash_or_relaunch(setup):
    dispatcher, job, snapshot, _ = setup
    (dispatcher.queue / "ready/broken.json").write_text('{')
    dispatcher.tick()
    assert (dispatcher.queue / "rejected/broken.json").exists()
    value = job("done")
    dispatcher.tick()
    complete(dispatcher)
    (dispatcher.queue / "ready/again.json").write_text(json.dumps(value))
    dispatcher.tick()
    assert not dispatcher.running and (dispatcher.queue / "rejected/again.json").exists()


def test_timeout_terminates_owned_process_group_and_releases_locks(setup):
    dispatcher, job, snapshot, _ = setup
    text = "import os,signal,time\nfrom pathlib import Path\nsignal.signal(signal.SIGTERM,signal.SIG_IGN)\npid=os.fork()\nif pid==0:\n Path(__file__).with_suffix('.child').write_text(str(os.getpid()))\n time.sleep(30)\nelse:\n time.sleep(30)\n"
    value = job("timeout", "diagnostic", [0], text=text, timeout=1)
    dispatcher.tick()
    child = Path(value["command"][1]).with_suffix(".child")
    deadline = time.monotonic() + 1
    while not child.exists() and time.monotonic() < deadline:
        time.sleep(.01)
    assert child.exists()
    pgid = dispatcher.running["timeout"]["process"].pid
    complete(dispatcher)
    assert not queue.group_processes(pgid)
    assert json.loads((dispatcher.queue / "jobs/timeout/receipt.json").read_text())["timed_out"]
    with queue.reservation(dispatcher.lab, [0]):
        pass


def test_worker_inherits_lease_after_parent_reservation_closes(setup):
    dispatcher, job, snapshot, _ = setup
    with queue.reservation(dispatcher.lab, [0]) as descriptors:
        process = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(5)"], pass_fds=descriptors, start_new_session=True)
    try:
        with pytest.raises(BlockingIOError):
            with queue.reservation(dispatcher.lab, [0]):
                pass
    finally:
        queue.terminate(process)
    with queue.reservation(dispatcher.lab, [0]):
        pass


def test_stable_launch_pause_is_not_spammed(setup, monkeypatch):
    dispatcher, job, snapshot, _ = setup
    job("wait")
    monkeypatch.setattr(dispatcher, "launch", lambda *a: (_ for _ in ()).throw(ValueError("RAM unavailable")))
    dispatcher.tick()
    dispatcher.tick()
    assert sum(event["event"] == "launch_paused" for event in events(dispatcher)) == 1


def test_declared_resource_budgets_and_shell_bypass(setup):
    dispatcher, job, snapshot, _ = setup
    first = job("large_left", "diagnostic", [0], ram=20)
    job("large_right", "diagnostic", [1], ram=20)
    dispatcher.tick()
    assert set(dispatcher.running) == {"large_left"}
    complete(dispatcher)
    value = {**first, "command": [sys.executable, "-c", "print('not the pinned entry')", first["command"][1]]}
    with pytest.raises(ValueError, match="Inline/module"):
        queue.validate(value)


def test_ready_recipe_cannot_change_its_archived_decision(setup):
    dispatcher, job, snapshot, _ = setup
    value = job("immutable")
    value["decision"] = "Changed after admission without retaining a new job"
    next((dispatcher.queue / "ready").glob("*.json")).write_text(json.dumps(value))
    dispatcher.tick()
    assert not dispatcher.running
    assert "immutable archived job" in json.loads((dispatcher.queue / "jobs/immutable/receipt.json").read_text())["detail"]


def test_rank_threads_are_capped_inside_reserved_cpu_allocation(setup):
    dispatcher, job, _, _ = setup
    job("rank_threads", cpu=2, worker_threads=1,
        text="import os\nassert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))\n")
    dispatcher.tick()
    assert len(dispatcher.running["rank_threads"]["cores"]) == 2
    complete(dispatcher)
    receipt = json.loads((dispatcher.queue / "jobs/rank_threads/receipt.json").read_text())
    assert receipt["exit_code"] == 0


def test_large_model_ram_and_rank_thread_limits(setup):
    _, job, _, _ = setup
    value = job("limits")
    assert queue.validate({**value, "max_ram_gib": 200, "cpu_threads": 24, "worker_threads": 4})
    with pytest.raises(ValueError, match="RAM"):
        queue.validate({**value, "max_ram_gib": 257})
    for threads in (0, 2, True):
        with pytest.raises(ValueError, match="worker_threads"):
            queue.validate({**value, "worker_threads": threads})


def test_gpu_memory_failure_retains_offending_measurement(setup):
    dispatcher, job, snapshot, _ = setup
    value = job("memory_cap", "diagnostic", [2], text="import time\ntime.sleep(5)\n")
    value["max_gpu_memory_mib"] = {"2": 32}
    queue.write(dispatcher.queue / "jobs/memory_cap/job.json", value)
    queue.write(next((dispatcher.queue / "ready").glob("*.json")), value)
    dispatcher.tick()
    snapshot["gpus"][2]["memory_mib"] = 60
    dispatcher.tick(dispatch=False)
    receipt = json.loads((dispatcher.queue / "jobs/memory_cap/receipt.json").read_text())
    assert receipt["reason"] == "gpu_memory_limit"
    assert receipt["resource_violation"]["gpus"]["2"] == {
        "observed_memory_mib": 60, "baseline_memory_mib": 18, "maximum_added_memory_mib": 32}
    with queue.reservation(dispatcher.lab, [2]):
        pass


def test_waiting_jobs_do_not_hash_inputs_during_busy_gpu_or_performance(setup, monkeypatch):
    dispatcher, job, snapshot, _ = setup
    job("performance", "performance", list(range(6)), text="import time\ntime.sleep(5)\n")
    job("waiting", "diagnostic", [1])
    snapshot["gpus"][0]["owners"] = [{"pid": 99, "type": "C"}]
    original = queue.sha
    monkeypatch.setattr(queue, "sha", lambda _: pytest.fail("Busy jobs must not hash pinned inputs"))
    dispatcher.tick()
    assert not dispatcher.running
    snapshot["gpus"][0]["owners"] = []
    monkeypatch.setattr(queue, "sha", original)
    dispatcher.tick()
    assert set(dispatcher.running) == {"performance"}
    monkeypatch.setattr(queue, "sha", lambda _: pytest.fail("Active performance must not hash queued inputs"))
    dispatcher.tick()


def test_two_hour_baseline_keeps_a_finite_duration_bound(setup):
    _, job, _, _ = setup
    admitted = job("two_hour_baseline", timeout=7200)
    assert queue.validate(admitted) == admitted
    with pytest.raises(ValueError, match="Invalid timeout_seconds"):
        job("above_two_hours", timeout=7201)
