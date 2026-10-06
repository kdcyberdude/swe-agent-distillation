"""One parent-admitted OpenScience task using the existing SRE verifier.

CPU dry-run is safe. --execute needs an exclusive parent GPU and Docker lease.
The acting container is removed before the hidden verifier is invoked.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
sys.path.insert(0, str(LAB / "adapters"))
sys.path.insert(0, str(LAB / "tests"))
import run_one_openscience_v1 as base  # noqa: E402
import run_one_openscience_v2 as v2  # noqa: E402
import openscience_live_qat_v19 as live  # noqa: E402
import native_cli_fake_v11 as proven  # noqa: E402
import openscience_socket_relay_v3 as relay  # noqa: E402
import offline_search_helper_v1 as offline  # noqa: E402

CANONICAL_NUMBER = 4
INSTANCE = "fastapi_14873"  # First queued canonical task; main selects the frozen manifest task.
MODEL = "gemma-4-31b-it-qat-w4a16-ct"
MODEL_DIR = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct"
IMAGE = proven.IMAGE
IMAGE_ID = proven.IMAGE_ID
MARKER_LABEL = proven.MARKER_LABEL
SOURCE_SHA = {
    "openscience_workstation_lab/adapters/offline_search_helper_v1.py": "b5d3213c676b78068f1cb667d867c35bb60913ee36d9b89c28fd6cceee377ead",
    "openscience_workstation_lab/runtime/helpers/rg-15.2.0": "e62198eb19b136b88c330af83647b5a962cb99b6b1f066758568f12de1974849",
    "openscience_workstation_lab/adapters/openscience_live_qat_v19.py": "20cddabd1fd0443823e00e44a6f0e5a6eba8dc02df53e682744e45b6ce493b52",
    "grpo_workstation_lab/adapters/vllm30_v2_resident_identity_v3.py":
        "ce8ad151fb169c0391546aec1d16ec743c935138f8323512ec4b0d7dd8c6fcbc",
    "benchmarks/run_one.py": "83e442a4b69f0fd3a6e71c87d89d1321b26d5da3ab3eb3681f67a281e41d4863",
    "openscience_workstation_lab/adapters/run_one_openscience_v1.py": proven.V1_SHA,
    "openscience_workstation_lab/adapters/run_one_openscience_v2.py": "3b03c674b0885afb8caac224302383598367ac6eac7cfcbd5440b07a8e7afda8",
    "openscience_workstation_lab/adapters/openscience_socket_relay_v3.py": proven.RELAY_SHA,
    "openscience_workstation_lab/tests/native_cli_fake_v11.py": "2da598bb29b190c695c43bb87083109f8fffc47867ae376e906e4f8bdbf77f62",
}


def source_gate() -> None:
    proven.source_gate()
    v2.source_gate()
    for relative, expected in SOURCE_SHA.items():
        if expected and base.sha256(ROOT / relative) != expected:
            raise RuntimeError(f"Source drift: {relative}")
    if not MODEL_DIR.is_dir():
        raise RuntimeError("Exact local QAT model directory is absent")
    if json.loads((ROOT / "benchmarks/task_ids.json").read_text())[CANONICAL_NUMBER - 1] != INSTANCE:
        raise RuntimeError("Canonical task #2 drift")


def expected_mounts(root: Path) -> dict[str, tuple[Path, bool]]:
    return {
        "/workspace": (root / "workspace", False),
        "/agent_home": (root / "private", False),
        "/bridge_socket": (root / "private/relay", True),
        "/bridge/relay.py": (proven.RELAY_PATH, True),
        "/opt/openscience/openscience": (proven.RUNTIME, True),
        "/sandbox/setup.py": (ROOT / "data/sandbox/setup.py", True),
        "/sandbox/pin_fastapi.py": (ROOT / "benchmarks/pin_fastapi.py", True),
    }


def validate_inspect(value: dict, root: Path, name: str, marker: str) -> dict:
    """Require live Docker state to match our exact isolated launch intent."""
    config, host = value.get("Config") or {}, value.get("HostConfig") or {}
    if config.get("User") != f"{os.getuid()}:{os.getgid()}":
        raise RuntimeError("Docker actor user differs from workspace owner")
    if (value.get("Name"), value.get("Image"), config.get("Image")) != ("/" + name, IMAGE_ID, IMAGE):
        raise RuntimeError("Docker name or image drift")
    if (config.get("Labels") or {}).get(MARKER_LABEL) != marker:
        raise RuntimeError("Docker invocation marker drift")
    if host.get("NetworkMode") != "none" or host.get("Privileged") is not False:
        raise RuntimeError("Docker network or privilege drift")
    if host.get("CapAdd") not in (None, []) or {str(x).lower() for x in host.get("CapDrop") or []} != {"all"}:
        raise RuntimeError("Docker capability drift")
    if not any(x in ("no-new-privileges", "no-new-privileges:true") for x in host.get("SecurityOpt") or []):
        raise RuntimeError("Docker new-privileges protection absent")
    if (host.get("NanoCpus"), host.get("Memory"), host.get("MemorySwap"), host.get("PidsLimit")) != (
            2_000_000_000, 8 * 1024**3, 8 * 1024**3, 128):
        raise RuntimeError("Docker resource limits drift")
    if host.get("PidMode") not in (None, "") or host.get("IpcMode") == "host":
        raise RuntimeError("Docker host namespace exposed")
    if host.get("Binds") or host.get("Devices") or host.get("DeviceRequests"):
        raise RuntimeError("Docker extra bind or device exposed")
    env = dict(item.split("=", 1) for item in config.get("Env") or [] if "=" in item)
    if any(env.get(key) != val for key, val in base.isolated_env().items()):
        raise RuntimeError("Docker isolated environment drift")
    if any(key in env for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "HF_TOKEN", "AWS_ACCESS_KEY_ID")):
        raise RuntimeError("Provider credential exposed")
    expected = expected_mounts(root)
    for entries, dest_key, mode_key, configured in (
            (host.get("Mounts") or [], "Target", "ReadOnly", True),
            (value.get("Mounts") or [], "Destination", "RW", False)):
        if len(entries) != len(expected):
            raise RuntimeError("Docker mount count drift")
        seen = set()
        for mount in entries:
            dest = mount.get(dest_key)
            if dest not in expected or dest in seen or mount.get("Type") != "bind":
                raise RuntimeError("Docker mount target drift")
            source, readonly = expected[dest]
            if Path(mount.get("Source", "")).resolve() != source.resolve():
                raise RuntimeError("Docker mount source drift")
            mode = mount.get(mode_key, False) if configured else mount.get(mode_key)
            if mode is not (readonly if configured else not readonly):
                raise RuntimeError("Docker mount write mode drift")
            seen.add(dest)
    return {"id": value["Id"], "image_id": value["Image"], "network": "none",
            "mounts": {key: {"source": str(path), "read_only": ro}
                       for key, (path, ro) in expected.items()}}


def inspect_owned(name: str, marker: str, root: Path) -> tuple[str, dict] | None:
    proc = subprocess.run(["docker", "inspect", name], text=True, capture_output=True, timeout=8)
    if proc.returncode:
        if "no such object" in proc.stderr.lower():
            return None
        raise RuntimeError(f"Docker inspection failed: {proc.stderr[-500:]}")
    values = json.loads(proc.stdout)
    if not isinstance(values, list) or len(values) != 1:
        raise RuntimeError("Docker inspection ambiguous")
    proof = validate_inspect(values[0], root, name, marker)
    container_id = values[0].get("Id")
    if not isinstance(container_id, str) or not re.fullmatch(r"[0-9a-f]{64}", container_id):
        raise RuntimeError("Docker ID invalid")
    return container_id, proof


def reconcile_attempt(root: Path, record: dict, name: str, marker: str,
                      *, launch_confirmed: bool) -> None:
    """Remove only an exact validated ID; leave ambiguous launches for parent."""
    try:
        owned = inspect_owned(name, marker, root)
        if owned is None:
            record["cleanup"]["named_actor_absent"] = True
            if not launch_confirmed:
                record["unresolved_container"] = {"name": name, "marker": marker,
                    "reason": "Docker launch ambiguous; parent must recheck name after unit exit"}
                record["status"] = "error"
            return
        container_id, proof = owned
        expected_id = record.get("actor_container_id") or record.get("actor_returned_id")
        if expected_id is not None and container_id != expected_id:
            raise RuntimeError("Docker actor ID changed after launch")
        if launch_confirmed and expected_id is None:
            raise RuntimeError("Confirmed Docker actor has no saved launch ID")
        record["cleanup"]["ownership_proof"] = proof
        proven.checked(["docker", "rm", "-f", container_id], timeout=20)
        if inspect_owned(name, marker, root) is not None:
            raise RuntimeError("Owned actor still exists after exact-ID removal")
        record["cleanup"]["actor_removed"] = True
    except BaseException as exc:
        record["unresolved_container"] = {"name": name, "marker": marker,
            "reason": f"Exact actor inspection/removal failed: {exc}"}
        record["status"] = "error"


def container_command(root: Path, name: str, marker: str) -> list[str]:
    command = ["docker", "run", "--rm", "-d", "--name", name,
               "--user", f"{os.getuid()}:{os.getgid()}",
               "--label", f"{MARKER_LABEL}={marker}",
               "--network=none", "--cpus=2", "--memory=8g", "--memory-swap=8g",
               "--pids-limit=128", "--cap-drop=ALL", "--security-opt=no-new-privileges"]
    for dest, (source, readonly) in expected_mounts(root).items():
        mount = f"type=bind,src={source},dst={dest}"
        command += ["--mount", mount + (",readonly" if readonly else "")]
    for key, value in base.isolated_env().items():
        command += ["--env", f"{key}={value}"]
    return command + ["--workdir", "/workspace", IMAGE, "sleep", "365d"]


def prepare(root: Path, plan: dict) -> dict:
    if root.exists():
        raise FileExistsError(root)
    for path in (root / "private/config", root / "private/data", root / "private/cache",
                 root / "private/state", root / "private/relay"):
        path.mkdir(parents=True, exist_ok=True)
    offline_helper = offline.stage(root / "private")
    config = base.config_for(plan, "http://127.0.0.1:9000/v1")
    config["sandbox"] = {"enabled": False}  # outer Docker is the sandbox
    config_path = root / "private/config/openscience.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    server_copy = root / "server_config.json"
    shutil.copyfile(plan["server_config_path"], server_copy)
    if base.sha256(server_copy) != plan["server_config_sha256"]:
        raise RuntimeError("Server config changed during preparation")
    source_dir = root / "source_snapshot_v9"
    source_dir.mkdir()
    sources = [Path(__file__), LAB / "adapters/openscience_live_qat_v19.py",
               ROOT / "grpo_workstation_lab/adapters/vllm30_v2_resident_identity_v3.py",
               ROOT / "benchmarks/run_one.py",
               LAB / "adapters/run_one_openscience_v1.py",
               LAB / "adapters/run_one_openscience_v2.py", proven.RELAY_PATH,
               LAB / "tests/native_cli_fake_v11.py",
               Path(offline.__file__), offline.HELPER]
    binding = json.loads(Path(plan["task_manifest_path"]).read_text())["service_binding"]
    sources.extend(ROOT / relative for relative in binding["source_sha256"])
    hashes = {}
    for source in sources:
        target = source_dir / source.name
        shutil.copyfile(source, target)
        digest = base.sha256(source)
        if base.sha256(target) != digest:
            raise RuntimeError(f"Source changed during snapshot: {source}")
        hashes[str(source.relative_to(ROOT))] = digest
    return {"offline_helper": offline_helper, "config_sha256": base.sha256(config_path), "config": str(config_path),
            "server_config_sha256": base.sha256(server_copy), "source_snapshots": hashes}


def verify_with_marker(harness, task: dict, patch: str, root: Path, marker: str) -> dict:
    """Keep shared verifier logic; add only an ownership label to its launch."""
    original = harness.command
    name = f"verify-{os.getpid()}-{task['instance_id']}"
    state = {"name": name, "marker": marker, "started_utc": datetime.now(timezone.utc).isoformat()}
    proven.write_json_atomic(root / "verifier_attempt.json", state)

    def command(args, **kwargs):
        if args[:3] == ["docker", "run", "-d"] and "--name" in args:
            at = args.index("--name")
            if args[at + 1] != name:
                raise RuntimeError("Verifier container name drift")
            args = [*args[:at], "--label", f"{MARKER_LABEL}={marker}", *args[at:]]
        return original(args, **kwargs)

    harness.command = command
    result = None
    verifier_error = None
    try:
        result = harness.verify(task, patch, root)
    except BaseException as exc:
        verifier_error = exc
    finally:
        harness.command = original
    check = subprocess.run(["docker", "inspect", name], text=True,
                           capture_output=True, timeout=8)
    if check.returncode == 0:
        proven.write_json_atomic(root / "verifier_unresolved.json", {
            "name": name, "marker": marker, "reason": "Container still exists after verifier cleanup"})
        raise RuntimeError(f"Verifier container {name} remains after existing verifier cleanup; marker={marker}")
    if "no such object" not in check.stderr.lower():
        proven.write_json_atomic(root / "verifier_unresolved.json", {
            "name": name, "marker": marker,
            "reason": f"Docker inspection ambiguous: {check.stderr[-300:]}"})
        raise RuntimeError(f"Verifier cleanup inspection ambiguous: {check.stderr[-300:]}")
    if verifier_error is not None:
        raise verifier_error
    return result


def run(root: Path, plan: dict) -> dict:
    source_gate()
    live_pre = live.attest(plan, require_full_lifetime=True)
    task = base.frozen_task(INSTANCE)
    harness = base.harness_module()
    prepared = prepare(root, plan)
    marker = uuid.uuid4().hex
    name = f"openscience-task-v9-{os.getpid()}-{marker[:12]}"
    record = {"status": "running", "instance_id": INSTANCE, "canonical_number": CANONICAL_NUMBER,
              "model": MODEL, "checkpoint": str(MODEL_DIR), "model_endpoint": plan["model_endpoint"],
              "plan": plan, "prepared": prepared, "name": name, "marker": marker,
              "cleanup": {}, "service_pre": live_pre,
              "started_utc": datetime.now(timezone.utc).isoformat()}
    began = time.monotonic()
    proven.write_json_atomic(root / "result.json", record)
    telemetry = None
    host = None
    host_thread = None
    socket_fd = None
    socket_path = root / "private/relay/model.sock"
    attempted = False
    launch_confirmed = False
    try:
        workspace = harness.start_workspace(task, root)
        record["snapshot_head"] = proven.checked(["git", "rev-parse", "HEAD"], cwd=workspace)
        telemetry, telemetry_url = v2.start_telemetry(plan["model_endpoint"], root,
            {"task_id": INSTANCE, "model": MODEL, "harness": "openscience",
             "harness_version": base.SOURCE_REVISION,
             "server_config_sha256": plan["server_config_sha256"]})
        socket_fd = os.open(root / "private/relay", os.O_RDONLY | os.O_DIRECTORY)
        bind_path = Path(f"/proc/self/fd/{socket_fd}/model.sock")
        host = relay.serve_host(bind_path, telemetry_url)
        if not socket_path.is_socket():
            raise RuntimeError("Private relay socket absent")
        host_thread = threading.Thread(target=host.serve_forever, daemon=True)
        host_thread.start()
        if live.attest(plan) != live_pre:
            raise RuntimeError("QAT service changed before Docker launch")
        argv = container_command(root, name, marker)
        proven.write_json_atomic(root / "container_attempt.json", {"name": name,
            "marker": marker, "argv": argv, "image_id": IMAGE_ID,
            "started_utc": datetime.now(timezone.utc).isoformat()})
        attempted = True
        returned_id = proven.checked(argv, timeout=25)
        record["actor_returned_id"] = returned_id
        proven.write_json_atomic(root / "result.json", record)
        owned = inspect_owned(name, marker, root)
        if owned is None or owned[0] != returned_id:
            raise RuntimeError("Docker launch ID or ownership mismatch")
        container_id, proof = owned
        launch_confirmed = True
        record["actor_container_id"] = container_id
        record["actor_docker_inspect"] = proof
        proven.write_json_atomic(root / "result.json", record)
        bootstrap_start = time.monotonic()
        v2.bounded_bootstrap(harness, container_id,
            {"repo": task["repo"], "created_at": task["created_at"]}, root / "sandbox_setup.log")
        record["bootstrap_seconds"] = time.monotonic() - bootstrap_start
        record["post_bootstrap_head"] = proven.checked(
            ["docker", "exec", "-w", "/workspace", container_id, "git", "rev-parse", "HEAD"])
        if live.attest(plan) != live_pre:
            raise RuntimeError("QAT service changed during sandbox bootstrap")
        uid_gid = f"{os.getuid()}:{os.getgid()}"
        # Bootstrap, agent and bridge share the UID that owns the private mounts.
        proven.checked(["docker", "exec", "-u", uid_gid, "-d", container_id,
                        "python", "/bridge/relay.py", "container", "--socket",
                        "/bridge_socket/model.sock"])
        ready_code = ("import urllib.request; r=urllib.request.urlopen("
                      "'http://127.0.0.1:9000/v1/models',timeout=2); "
                      "assert r.status==200; assert b'gemma-4-31b-it-qat-w4a16-ct' in r.read(1048576)")
        deadline = time.monotonic() + 10
        while True:
            result = subprocess.run(["docker", "exec", "-u", uid_gid, container_id,
                "python", "-c", ready_code], text=True, capture_output=True, timeout=4)
            if result.returncode == 0:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Private model bridge unavailable: {result.stderr[-300:]}")
            time.sleep(0.25)
        record["bridge_ready"] = True
        cli = ["docker", "exec", "-u", uid_gid, "-w", "/workspace", container_id,
               *base.cli_argv(plan, harness.cli_prompt(task))]
        actor_start = time.monotonic()
        try:
            run = subprocess.run(cli, text=True, capture_output=True,
                                 timeout=plan["deadline"] + 30)
            (root / "events.jsonl").write_text(run.stdout)
            (root / "cli_stderr.log").write_text(run.stderr)
            record["agent_exit_code"] = run.returncode
            record["actor_seconds"] = time.monotonic() - actor_start
        except subprocess.TimeoutExpired as exc:
            (root / "events.jsonl").write_bytes(exc.stdout or b"")
            (root / "cli_stderr.log").write_bytes(exc.stderr or b"")
            raise TimeoutError("OpenScience actor exceeded outer deadline") from exc
        if run.returncode:
            raise RuntimeError("OpenScience actor exited nonzero")
        if live.attest(plan) != live_pre:
            raise RuntimeError("QAT service changed during OpenScience actor")
        record["agent_done"] = base.parse_done(root / "events.jsonl")
        events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
        record["completed_bash_calls"] = sum(
            event.get("type") == "tool_use"
            and event.get("part", {}).get("tool") == "bash"
            and event.get("part", {}).get("state", {}).get("status") == "completed"
            for event in events)
    except BaseException as exc:
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if attempted:
            reconcile_attempt(root, record, name, marker, launch_confirmed=launch_confirmed)
        if host:
            try:
                host.shutdown()
                host.server_close()
                host_thread.join(timeout=3)
                record["cleanup"]["host_relay_stopped"] = True
            except BaseException as exc:
                record["cleanup"]["host_relay_error"] = repr(exc)
                record["status"] = "error"
        socket_path.unlink(missing_ok=True)
        if socket_fd is not None:
            os.close(socket_fd)
        if telemetry:
            try:
                harness.stop_telemetry_proxy(telemetry)
                record["cleanup"]["telemetry_stopped"] = True
            except BaseException as exc:
                record["cleanup"]["telemetry_error"] = repr(exc)
                record["status"] = "error"
        if (root / "llm_requests.jsonl").is_file():
            try:
                record["telemetry"] = harness.summarize_telemetry(root / "llm_requests.jsonl")
                requests = [json.loads(line) for line in (root / "llm_requests.jsonl").read_text().splitlines()]
                record["model_tool_result_requests"] = sum(
                    item.get("event") == "model_call_started"
                    and "tool" in (item.get("request_roles") or []) for item in requests)
                record["protocol_qualified"] = (record.get("completed_bash_calls", 0) > 0
                                                and record["model_tool_result_requests"] > 0)
            except BaseException as exc:
                record["cleanup"]["telemetry_parse_error"] = repr(exc)
                record["status"] = "error"
        record["elapsed_before_verifier_seconds"] = time.monotonic() - began
        proven.write_json_atomic(root / "result.json", record)
    if record["status"] == "error" or record.get("unresolved_container"):
        return record
    try:
        record["service_post"] = live.attest(plan)
        if record["service_post"] != live_pre:
            raise RuntimeError("QAT service changed before verifier")
    except BaseException as exc:
        record["status"] = "service_error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        proven.write_json_atomic(root / "result.json", record)
        return record
    # The actor container is gone. Only now may hidden verifier inputs be staged.
    patch = harness.collect_patch(root / "workspace")
    (root / "agent.patch").write_text(patch)
    record["patch_sha256"] = base.sha256(root / "agent.patch")
    record["verifier_marker"] = uuid.uuid4().hex
    proven.write_json_atomic(root / "result.json", record)
    try:
        verifier_start = time.monotonic()
        record["verification"] = verify_with_marker(harness, task, patch, root,
                                                     record["verifier_marker"])
        record["verifier_seconds"] = time.monotonic() - verifier_start
        record["status"] = "complete"
    except BaseException as exc:
        record["status"] = "verifier_error"
        record["error"] = f"{type(exc).__name__}: {exc}"
    record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    record["elapsed_total_seconds"] = time.monotonic() - began
    proven.write_json_atomic(root / "result.json", record)
    return record


def main() -> None:
    global CANONICAL_NUMBER, INSTANCE
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8023/v1")
    parser.add_argument("--server-config", type=Path, required=True)
    parser.add_argument("--service-root", type=Path, required=True)
    parser.add_argument("--task-manifest", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--canonical-task-number", type=int, required=True)
    args = parser.parse_args()
    CANONICAL_NUMBER = args.canonical_task_number
    ids = json.loads((ROOT / "benchmarks/task_ids.json").read_text())
    cohort = json.loads((LAB / "cohorts_v1.json").read_text())["stage_one_24"]
    task_manifest = json.loads(args.task_manifest.read_text())
    if not 1 <= CANONICAL_NUMBER <= 24 or cohort != ids[:24]:
        raise SystemExit("Task must belong to the frozen canonical first24 cohort")
    INSTANCE = ids[CANONICAL_NUMBER - 1]
    if (task_manifest.get("canonical_task_number") != CANONICAL_NUMBER
            or task_manifest.get("instance_id") != INSTANCE):
        raise SystemExit("Task selection differs from the frozen task manifest")
    if base.sha256(ROOT / "data/snapshots" / f"{INSTANCE}.tgz") != task_manifest.get("public_snapshot_sha256"):
        raise SystemExit("Public task snapshot differs from the frozen task manifest")
    source_gate()
    root = args.output_dir.resolve()
    if LAB not in root.parents or root.exists():
        raise SystemExit("Output must be a new path inside the OpenScience lab")
    server = json.loads(args.server_config.read_text())
    argv = server.get("argv") or []
    if not (str(MODEL_DIR) in argv and MODEL in argv and "32768" in argv and "8023" in argv):
        raise SystemExit("Server config does not pin the exact QAT model, alias, context and port")
    endpoint = base.checked_local_url(args.base_url)
    if endpoint != "http://127.0.0.1:8023/v1":
        raise SystemExit("This version pins the parent-served QAT endpoint at port 8023")
    if not args.execute:
        print(json.dumps({"dry_run": True, "instance_id": INSTANCE, "canonical_number": CANONICAL_NUMBER,
            "model": MODEL, "checkpoint": str(MODEL_DIR), "endpoint": endpoint,
            "server_config_sha256": base.sha256(args.server_config),
            "service_root_required_at_execution": str(args.service_root.resolve()),
            "task_manifest_required_at_execution": str(args.task_manifest.resolve()),
            "service_attestation_status": "not_checked_in_dry_run",
            "requires_parent_owned_live_service_and_docker_lease": True}, indent=2))
        return
    plan = {"instance_id": INSTANCE, "model": MODEL, "model_endpoint": endpoint,
            "output_dir": str(root),
            "context": 32768, "max_output": 2048, "steps": 24, "deadline": 900,
            "server_config_path": str(args.server_config.resolve()),
            "server_config_sha256": base.sha256(args.server_config),
            "service_root": str(args.service_root.resolve()),
            "service_manifest_sha256": base.sha256(args.service_root / "manifest.json"),
            "service_attestation_sha256": base.sha256(args.service_root / "pre_request_attestation.json"),
            "service_promotion_sha256": base.sha256(args.service_root / "promotion.json"),
            "task_manifest_path": str(args.task_manifest.resolve()),
            "task_manifest_sha256": base.sha256(args.task_manifest),
            "grader_version": base.harness_module().GRADER_VERSION,
            "image_id": IMAGE_ID, "vendor_revision": base.SOURCE_REVISION,
            "runtime_sha256": proven.RUNTIME_SHA}
    if os.environ.get("GRPO_LAB_BOUNDED_DOCKER") != "1":
        raise SystemExit("Parent must set GRPO_LAB_BOUNDED_DOCKER=1 for existing verifier limits")
    live.await_initial_attestation(plan)
    result = run(root, plan)
    print(json.dumps({"status": result["status"], "result": str(root / "result.json")}))
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
