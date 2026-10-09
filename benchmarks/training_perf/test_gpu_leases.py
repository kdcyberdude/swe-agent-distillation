"""CPU-only cross-process checks of benchmark and legacy lab lock exclusion."""
from contextlib import contextmanager
import fcntl
import importlib.util
import multiprocessing
from pathlib import Path
import sys

import pytest


spec = importlib.util.spec_from_file_location(
    "training_perf_launcher", Path(__file__).with_name("run.py"))
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def _hold(directory, uuids, connection, lab_exclusive):
    try:
        if lab_exclusive:
            # Existing lab launchers hold EX during admission/state mutation,
            # then release it while their registered active jobs keep running.
            with (directory / "lease.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                connection.send("acquired")
                connection.recv()
        else:
            with launcher.gpu_leases(directory, uuids):
                connection.send("acquired")
                connection.recv()
    except RuntimeError as error:
        connection.send(str(error))
    finally:
        connection.close()


@contextmanager
def holder(directory, uuids=(), *, lab_exclusive=False):
    # Spawn avoids inheriting a parent's flock descriptors into the contender.
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_hold, args=(directory, uuids, child, lab_exclusive))
    process.start()
    child.close()
    status = None
    try:
        assert parent.poll(10), "Lease acquisition blocked instead of failing fast"
        status = parent.recv()
        yield status
    finally:
        if status == "acquired" and process.is_alive():
            parent.send("release")
        process.join(timeout=10)
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
            pytest.fail("Lease holder did not release promptly")
        parent.close()
        assert process.exitcode == 0


def test_disjoint_gpus_run_together_and_exclude_lab_admission(tmp_path):
    with holder(tmp_path, ["GPU-a"]) as first:
        assert first == "acquired"
        with holder(tmp_path, ["GPU-b"]) as second:
            assert second == "acquired"
            with (tmp_path / "lease.lock").open("a") as lock:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Ending one benchmark must not let lab admission bypass the other.
        with (tmp_path / "lease.lock").open("a") as lock:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with holder(tmp_path, lab_exclusive=True) as status:
        assert status == "acquired"


def test_overlapping_gpu_fails_and_releases_partial_acquisitions(tmp_path):
    with holder(tmp_path, ["GPU-b"]) as first:
        assert first == "acquired"
        # Sorting acquires a first, then fails on b. ExitStack must release a.
        with holder(tmp_path, ["GPU-b", "GPU-a"]) as overlap:
            assert "Selected GPU already has a benchmark lease: GPU-b" == overlap
        with holder(tmp_path, ["GPU-a"]) as disjoint:
            assert disjoint == "acquired"
    with holder(tmp_path, ["GPU-b", "GPU-a"]) as released:
        assert released == "acquired"


def test_legacy_exclusive_lab_lock_blocks_every_benchmark(tmp_path):
    with holder(tmp_path, lab_exclusive=True) as legacy:
        assert legacy == "acquired"
        with holder(tmp_path, ["GPU-a"]) as benchmark:
            assert benchmark == "Lab admission or maintenance holds the resource lease"
    with holder(tmp_path, ["GPU-a"]) as released:
        assert released == "acquired"


def test_body_failure_releases_all_leases(tmp_path):
    with pytest.raises(ValueError, match="worker failed"):
        with launcher.gpu_leases(tmp_path, ["GPU-b", "GPU-a"]) as lease:
            assert lease["lab_lock_mode"] == "shared"
            assert [Path(path).stem for path in lease["exclusive_gpu_locks"]] == ["GPU-a", "GPU-b"]
            raise ValueError("worker failed")
    with holder(tmp_path, ["GPU-a", "GPU-b"]) as released:
        assert released == "acquired"


def test_registered_lab_job_still_blocks_launch_after_admission_unlocks(tmp_path, monkeypatch):
    import json

    directory = tmp_path / "grpo_workstation_lab/orchestration"
    directory.mkdir(parents=True)
    (directory / "state.json").write_text(json.dumps({"active_lab_jobs": [{"id": "existing"}]}))
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run.py", "--label", "active_job", "--gpus", "0", "--", "unused"])
    def unexpected_gpu_query(*args, **kwargs):
        pytest.fail("Registered lab job must be rejected before querying or loading GPUs")
    monkeypatch.setattr(launcher.subprocess, "check_output", unexpected_gpu_query)
    with pytest.raises(RuntimeError, match="A lab job is registered active"):
        launcher.main()
    with holder(directory, [launcher.UUIDS[0]]) as released:
        assert released == "acquired"


def test_gpu6_remains_excluded(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run.py", "--label", "gpu6", "--gpus", "6", "--", "unused"])
    with pytest.raises(SystemExit) as error:
        launcher.main()
    assert error.value.code == 2
    assert not (tmp_path / "benchmarks/results/training_perf").exists()
