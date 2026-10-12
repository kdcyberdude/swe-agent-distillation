# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""CPU controls: default entry, fixture isolation, real cleanup control flow."""
import copy
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
P = "e2b-grpo-astra-original-cycle-resume-20261011-"


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (P + name + "-v1.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rejected(call):
    try:
        call()
    except (ValueError, KeyError):
        return
    raise AssertionError("Invalid condition admitted")


prep, worker = load("prepare"), load("refcheck")
ready = json.loads((HERE / (P + "readiness-v2.json")).read_text())
packet = json.loads((HERE / "e2b-grpo-eight-request-resume-20261008-packet-v1.json").read_text())
ids = ["one", "two", "three", "four", "fastapi_14301"]
task = dict(instance_id="fastapi_14301", base_commit="972a967d5d3fa24d450637c36c6b7ad1f1d8c1b6",
            patch="reference", test_patch="test", repo="fastapi/fastapi", created_at="date")
partition = {"partitions": {"train": [{"tasks": [{"instance_id": task["instance_id"]}]}],
                            "test": [], "validation": [], "quarantine": []}}
assert prep.check_fixture(packet, task, ids, partition)["TRAIN_only"]
for key, value in (("seeds", [731731]*6), ("learner_sequence_max", 32768), ("task_id", "other")):
    bad = copy.deepcopy(packet)
    bad[key] = value
    rejected(lambda: prep.check_fixture(bad, task, ids, partition))
bad_partition = copy.deepcopy(partition)
bad_partition["partitions"]["test"] = bad_partition["partitions"]["train"]
rejected(lambda: prep.check_fixture(packet, task, ids, bad_partition))
ref = dict(resolved=True, pytest_exit_code=0, failure_stage=None, test_targets=["test.py"], excluded_tests=[])
base = dict(resolved=False, pytest_exit_code=1, failure_stage="pytest", test_targets=["test.py"], excluded_tests=[])
assert worker.outcomes(ref, base)
for bad in (ref, {**base, "pytest_exit_code": 2}, {**base, "failure_stage": "test_patch_apply"}, {**base, "test_targets": []}):
    assert not worker.outcomes(ref, bad)
result = subprocess.run(["uv", "run", "--no-project", "--offline", str(HERE / (P + "refcheck-v1.py"))],
                        capture_output=True, text=True, timeout=30)
assert result.returncode == 0 and "Default off" in result.stdout
helpers = worker.docker_helpers((HERE / "e2b_full_cycle_parent_v3.py").read_text())
assert callable(helpers.cleanup_containers) and callable(helpers.collector_docker_receipts)
for fail_baseline in (False, True):
    calls = []
    with tempfile.TemporaryDirectory(prefix=P) as directory:
        temp = Path(directory)
        (temp / "e2b_full_cycle_parent_v3.py").write_text("fixture")
        (temp / "ready.json").write_text(json.dumps({**ready, "refcheck_source_sha256": {}}))
        runner = SimpleNamespace(load_task=lambda _: task, command=lambda *a, **k: None,
            start_workspace=lambda *a: None, grader_image_id=lambda: "image", GRADER_VERSION="fixture")

        def verify(task, patch, arm):
            calls.append(("verify", arm.name))
            if not patch and fail_baseline:
                raise RuntimeError("synthetic verifier setup failure")
            return ref if patch else base

        runner.verify = verify

        @contextmanager
        def context(*args):
            calls.append(("enter", args[-1].name))
            yield

        def cleanup(path, token, run):
            calls.append(("cleanup", path.parent.name))
            return [{"synthetic_cleanup": True}]

        actual = {name: getattr(worker, name) for name in ("ROOT", "HERE", "READY", "sha", "load", "docker_helpers")}
        old_affinity = worker.os.sched_getaffinity
        old_env = {key: os.environ.get(key) for key in ("E2B_ORIGINAL_K6_ROOT_REFCHECK", "CUDA_VISIBLE_DEVICES", "GRPO_LAB_BOUNDED_DOCKER")}
        try:
            worker.ROOT = worker.HERE = temp
            worker.READY = temp / "ready.json"
            worker.sha = lambda path, limit: ("ready" if Path(path) == worker.READY else
                ready["fixture"]["tasks_sha256"] if str(path).endswith("tasks.jsonl") else ready["snapshot"]["expected_sha256"])
            worker.load = lambda path, name: runner if name.endswith("runner") else SimpleNamespace()
            worker.docker_helpers = lambda source: SimpleNamespace(collector_docker_receipts=context, cleanup_containers=cleanup)
            worker.os.sched_getaffinity = lambda _: {12, 13}
            os.environ.update(E2B_ORIGINAL_K6_ROOT_REFCHECK="1", CUDA_VISIBLE_DEVICES="", GRPO_LAB_BOUNDED_DOCKER="1")
            args = SimpleNamespace(readiness_sha256="ready", expected_image_id="image", output=str(temp / "output"))
            code = worker.run(args)
            report = json.loads((temp / "output/refcheck.json").read_text())
            assert code == int(fail_baseline) and report["passed"] == (not fail_baseline)
            assert ("cleanup", "reference") in calls and ("cleanup", "baseline") in calls
        finally:
            for name, value in actual.items():
                setattr(worker, name, value)
            worker.os.sched_getaffinity = old_affinity
            for key, value in old_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
report = dict(schema="e2b_original_cycle_refcheck_cpu_controls_v1", passed=True,
              fixture_negative_cases=4, outcome_negative_cases=4, physical_default_off=True,
              real_frozen_Docker_helpers_AST_loaded=True,
              actual_refcheck_control_flow_synthetic_success_and_failure_cleanup=True,
              actual_Docker_GPU_model_queue_lease_actions=0, runtime_or_quality_qualified=False,
              limitation="Hash/image/runner/container leaves replaced with declared synthetic collaborators")
with (HERE / (P + "proof-v2.json")).open("x") as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")
print(json.dumps(report))
