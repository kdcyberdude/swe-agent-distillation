"""Disjoint group scheduling and cross-process extension progress."""

import fcntl
import json
import multiprocessing
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import resum_extension_group as group_runner


def extension_plan():
    plan = group_runner.experiment.load_plan()
    tasks = json.loads((group_runner.ROOT / "benchmarks/focused_tasks.json").read_text())["tasks"]
    return {**plan, "experiment_id": "resum-48-v1",
            "tasks": [entry["instance_id"] for entry in tasks], "seeds": [42, 43]}


def test_two_seed_extension_is_disjoint_and_balanced():
    plan = extension_plan()
    slow = group_runner.group_jobs(plan, "4090")
    fast = group_runner.group_jobs(plan, "5090")
    assert len(slow) == len(fast) == 144
    assert not ({job["id"] for job in slow} & {job["id"] for job in fast})
    assert len({job["id"] for job in slow + fast}) == 288
    assignments = {}
    for job in slow + fast:
        assignments.setdefault((job["task"], job["arm"]), set()).add(job["group"])
    assert all(groups == {"4090", "5090"} for groups in assignments.values())


def test_group_manifest_freezes_controller_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(group_runner.experiment, "RESULTS", tmp_path)
    monkeypatch.setattr(group_runner.experiment, "desired_manifest",
                        lambda plan: {"plan": plan})
    plan = extension_plan()
    root = tmp_path / "resum-48-v1"
    root.mkdir()
    group_runner.freeze_group_manifest(plan)
    original = (root / "group_controller_manifest.json").read_bytes()
    group_runner.freeze_group_manifest(plan)
    assert (root / "group_controller_manifest.json").read_bytes() == original
    changed = json.loads(original)
    changed["controller_sha256"] = "wrong"
    (root / "group_controller_manifest.json").write_text(json.dumps(changed))
    with pytest.raises(RuntimeError, match="controller/manifest changed"):
        group_runner.freeze_group_manifest(plan)


def _write_progress(root: Path, key: str) -> None:
    group_runner.experiment.RESULTS = root
    plan = {"experiment_id": "separate-progress"}
    for _ in range(20):
        group_runner.with_progress_lock(plan, {"id": key, "group": key}, "running")


def test_progress_updates_serialize_across_processes(tmp_path):
    (tmp_path / "separate-progress").mkdir()
    context = multiprocessing.get_context("fork")
    left = context.Process(target=_write_progress, args=(tmp_path, "4090"))
    right = context.Process(target=_write_progress, args=(tmp_path, "5090"))
    left.start()
    right.start()
    left.join(timeout=10)
    right.join(timeout=10)
    assert left.exitcode == right.exitcode == 0
    progress = json.loads((tmp_path / "separate-progress/progress.json").read_text())
    assert {"4090", "5090"} == set(progress["jobs"])
    assert all(len(job["events"]) == 20 for job in progress["jobs"].values())


def test_group_mode_rejects_exclusive_extension_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(group_runner.experiment, "RESULTS", tmp_path)
    root = tmp_path / "resum-48-v1"
    root.mkdir()
    mode_path = root / ".extension_mode.lock"
    plan = {"experiment_id": "resum-48-v1", "seeds": [42]}
    with mode_path.open("a+") as mode_lock:
        fcntl.flock(mode_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            group_runner.run_group(plan, "4090")


def test_cleanup_failure_is_visible_in_group_status(tmp_path, monkeypatch):
    monkeypatch.setattr(group_runner.experiment, "RESULTS", tmp_path)
    plan = {"experiment_id": "test-group", "groups": {"4090": {"gpus": [2, 3, 4]}}}
    job = {"id": "one", "group": "4090", "arm": "summary32k", "task": "rich_3067", "seed": 42}
    config = tmp_path / "server.json"
    config.write_text("{}")
    monkeypatch.setattr(group_runner, "group_jobs", lambda *_: [job])
    monkeypatch.setattr(group_runner, "freeze_group_manifest", lambda *_: None)
    monkeypatch.setattr(group_runner, "preflight", lambda *_: None)
    monkeypatch.setattr(group_runner.experiment, "start_server", lambda *_: (None, config))

    def finish_job(*_):
        result = group_runner.experiment.run_dir(plan, job) / "result.json"
        result.parent.mkdir(parents=True)
        result.write_text('{"status": "complete"}')

    monkeypatch.setattr(group_runner.experiment, "run_group", finish_job)
    monkeypatch.setattr(group_runner.experiment, "stop_children", lambda: None)
    monkeypatch.setattr(group_runner.collect, "cleanup_owned_containers",
                        lambda *_: (_ for _ in ()).throw(RuntimeError("cleanup failed")))
    released = []
    monkeypatch.setattr(group_runner.experiment, "wait_gpu_release", lambda gpus: released.append(gpus))
    with pytest.raises(RuntimeError, match="cleanup failed"):
        group_runner.run_group(plan, "4090")
    assert released == [[2, 3, 4]]
    status = json.loads((tmp_path / "test-group/group_4090_status.json").read_text())
    assert status["stage"] == "error"
    assert "cleanup failed" in status["error"]


def _finalize_report(root: Path) -> None:
    group_runner.experiment.RESULTS = root
    job = {"id": "one", "group": "4090", "arm": "summary32k", "task": "rich_3067"}
    group_runner.experiment.ordered_jobs = lambda *_: [job]

    def record_report(_plan):
        with (root / "test-report/creator_calls").open("a") as output:
            output.write("x")
        return {"complete": True}

    group_runner.experiment.report = record_report
    group_runner.finalize_if_complete({"experiment_id": "test-report"})


def test_report_creation_serialize_across_processes(tmp_path):
    result = tmp_path / "test-report/summary32k/rich_3067/result.json"
    result.parent.mkdir(parents=True)
    result.write_text('{"status": "complete"}')
    context = multiprocessing.get_context("fork")
    left = context.Process(target=_finalize_report, args=(tmp_path,))
    right = context.Process(target=_finalize_report, args=(tmp_path,))
    left.start()
    right.start()
    left.join(timeout=10)
    right.join(timeout=10)
    assert left.exitcode == right.exitcode == 0
    assert (tmp_path / "test-report/creator_calls").read_text() == "x"
    assert json.loads((tmp_path / "test-report/report.json").read_text()) == {"complete": True}
