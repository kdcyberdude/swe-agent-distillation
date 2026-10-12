# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Default-off root CPU/Docker fixture check; never imports a model/framework."""
import argparse
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import time
from types import SimpleNamespace
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P = "e2b-grpo-astra-original-cycle-resume-20261011-"
READY = HERE / (P + "readiness-v2.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path, limit):
    path = Path(path)
    before = path.stat()
    require(before.st_size <= limit, "Hash cost cap exceeded")
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        while block := stream.read(min(2**20, limit-count+1)):
            count += len(block)
            require(count <= limit, "Hash grew past cap")
            digest.update(block)
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns), "File changed")
    return digest.hexdigest()


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def docker_helpers(source):
    # Execute only the unchanged five ownership/cleanup functions, no parent imports.
    names = {"docker_intent", "container_owned", "container_compliant", "cleanup_containers", "collector_docker_receipts"}
    nodes = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name in names]
    require({node.name for node in nodes} == names, "Original container helpers missing")
    ns = dict(Path=Path, os=os, re=re, time=time, json=json, subprocess=subprocess,
              contextmanager=contextmanager, require=require, owner=SimpleNamespace(write=write),
              read=lambda path: json.loads(Path(path).read_text()), DOCKER="/usr/bin/docker", LABEL="codex.e2b_cycle_owner")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "original-parent-container-helpers", "exec"), ns)
    return SimpleNamespace(**ns)


def outcomes(reference, baseline):
    return (reference.get("resolved") is True and reference.get("pytest_exit_code") == 0
            and reference.get("failure_stage") is None
            and baseline.get("resolved") is False and baseline.get("pytest_exit_code") == 1
            and baseline.get("failure_stage") == "pytest"
            and reference.get("test_targets") == baseline.get("test_targets")
            and bool(reference.get("test_targets"))
            and reference.get("excluded_tests") == baseline.get("excluded_tests") == [])


def run(args):
    require(os.environ.get("E2B_ORIGINAL_K6_ROOT_REFCHECK") == "1", "Root opt-in required")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and set(os.sched_getaffinity(0)) == {12, 13},
            "Root must allocate CPU12,13 and empty CUDA")
    require(os.environ.get("GRPO_LAB_BOUNDED_DOCKER") == "1", "Original bounded Docker required")
    require(sha(READY, 2**20) == args.readiness_sha256, "Root sealed readiness differs")
    ready = json.loads(READY.read_text())
    require(ready["source_fixture_passed"] is True, "Source/fixture gate did not pass")
    for path, expected in ready["refcheck_source_sha256"].items():
        require(sha(path, 4*2**20) == expected, "Refcheck source changed: " + path)
    snapshot = ROOT / "data/snapshots/fastapi_14301.tgz"
    require(sha(snapshot, 256*2**20) == ready["snapshot"]["expected_sha256"], "Snapshot content changed")
    require(sha(ROOT / "data/tasks.jsonl", 4*2**20) == ready["fixture"]["tasks_sha256"], "Task registry changed")
    output = Path(args.output)
    require(output.is_absolute(), "Absolute fresh output required")
    output.mkdir(mode=0o700, parents=False, exist_ok=False)
    runner = load(ROOT / "benchmarks/run_one.py", "_e2b_original_refcheck_runner")
    reset = load(HERE / "e2b_public_episode_v2.py", "_e2b_original_refcheck_reset")
    helpers = docker_helpers((HERE / "e2b_full_cycle_parent_v3.py").read_text())
    original_run = subprocess.run
    task = runner.load_task("fastapi_14301")
    resets = []
    token = "original-k6-refcheck-" + uuid.uuid4().hex
    deadline = time.monotonic() + 540
    old_command, old_start = runner.command, runner.start_workspace
    def bounded_command(argv, *, cwd=None, timeout=None):
        remaining = deadline-time.monotonic()
        require(remaining > 0, "Refcheck540s work budget exhausted")
        return old_command(argv, cwd=cwd, timeout=min(timeout or remaining, remaining))
    def checked_start(task, directory):
        workspace = old_start(task, directory)
        head = runner.command(["git", "rev-parse", "HEAD"], cwd=workspace)
        witness = reset.verify_snapshot_reset(task, {"snapshot_sha256": ready["snapshot"]["expected_sha256"]},
                                              workspace, head, runner.command)
        resets.append(dict(workspace=str(workspace), **witness))
        return workspace
    runner.command, runner.start_workspace = bounded_command, checked_start
    receipt = dict(schema="e2b_original_task5_root_refcheck_v1", passed=False, output=str(output),
                   source_ready_sha256=args.readiness_sha256, task=ready["fixture"], snapshot=ready["snapshot"],
                   token=token, results={}, cleanup=[], resets=resets, model_GPU_calls=0)
    try:
        image = runner.grader_image_id()
        require(image == args.expected_image_id, "Root admitted Docker image changed")
        receipt.update(grader_image_id=image, grader_version=runner.GRADER_VERSION)
        for label, patch in (("reference", task["patch"]), ("baseline", "")):
            arm = output / label
            arm.mkdir()
            intents = arm / "container-receipts"
            try:
                with helpers.collector_docker_receipts(intents, token, arm):
                    receipt["results"][label] = runner.verify(task, patch, arm)
            finally:
                receipt["cleanup"].extend(helpers.cleanup_containers(intents, token, original_run))
        require(runner.grader_image_id() == image, "Docker image changed during refcheck")
        receipt["passed"] = outcomes(receipt["results"]["reference"], receipt["results"]["baseline"])
        require(receipt["passed"], "Reference success and discriminating baseline failure required")
    except Exception as error:
        receipt.update(passed=False, error_type=type(error).__name__, error=str(error))
    finally:
        runner.command, runner.start_workspace = old_command, old_start
        write(output / "refcheck.json", receipt)
    return 0 if receipt["passed"] else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-run-refcheck", action="store_true")
    parser.add_argument("--readiness-sha256")
    parser.add_argument("--expected-image-id")
    parser.add_argument("--output")
    args = parser.parse_args()
    if not args.root_run_refcheck:
        print("Default off: source-ready refcheck only; no Docker/GPU action")
        return 0
    require(all((args.readiness_sha256, args.expected_image_id, args.output)), "Root sealed pins/image/output required")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
