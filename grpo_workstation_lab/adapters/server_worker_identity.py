"""Capture and compare a live vLLM unit's process and GPU identity.

This attests process/configuration continuity, never resident tensor bytes.
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit

from server_identity import MODEL, MODEL_PATH, expected_proc_argv, models_at, option, sha256, stable_models_response


SOURCE_FILES = ("__init__.py", "config/model.py", "model_executor/models/gemma4.py",
                "v1/sample/sampler.py", "v1/worker/gpu/sample/sampler.py",
                "entrypoints/openai/chat_completion/serving.py")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _process(pid: int, proc_root: Path) -> dict:
    directory = proc_root / str(pid)
    raw = (directory / "cmdline").read_bytes()
    argv = [part.decode() for part in raw.split(b"\0") if part]
    stat = (directory / "stat").read_text()
    ticks = int(stat.rsplit(") ", 1)[1].split()[19])
    cgroup = (directory / "cgroup").read_text().splitlines()
    if not argv or ticks <= 0 or not cgroup:
        raise ValueError(f"Incomplete live process identity: {pid}")
    return {"pid": pid, "start_ticks": ticks, "cmdline_sha256": _digest(raw),
            "argv": argv, "cgroup": cgroup}


def _members(cgroup_dir: Path) -> set[int]:
    if not cgroup_dir.is_dir():
        raise ValueError("Unit cgroup is absent")
    members = set()
    for path in [cgroup_dir, *sorted(p for p in cgroup_dir.rglob("*") if p.is_dir())]:
        procs = path / "cgroup.procs"
        if not procs.is_file():
            raise ValueError("Unit cgroup process list is absent")
        members.update(int(row) for row in procs.read_text().splitlines() if row.strip())
    if not members:
        raise ValueError("Unit cgroup has no processes")
    return members


def _compute_map(csv: str) -> dict[int, str]:
    result = {}
    for row in csv.splitlines():
        if not row.strip():
            continue
        parts = [part.strip() for part in row.split(",")]
        if len(parts) != 2 or not parts[0].startswith("GPU-"):
            raise ValueError("Malformed nvidia-smi compute process row")
        pid = int(parts[1])
        if pid in result and result[pid] != parts[0]:
            raise ValueError("Compute worker is mapped to multiple GPUs")
        result[pid] = parts[0]
    return result


def capture(*, config_path: Path, unit: str, control_group: str, main_pid: int,
            active_state: str, proc_root: Path, cgroup_root: Path, compute_csv: str,
            expected_uuids: list[str], expected_workers: int, vllm_root: Path,
            vllm_version: str, models_response: dict, base_url: str) -> dict:
    if active_state != "active" or not control_group.startswith("/") or ".." in Path(control_group).parts:
        raise ValueError("Unit is inactive or its cgroup is invalid")
    config = json.loads(config_path.read_text())
    argv = config.get("argv")
    if not isinstance(argv, list) or len(argv) < 3 or any(not isinstance(x, str) for x in argv):
        raise ValueError("Server argv missing")
    if (Path(config.get("model_path", "")).resolve() != MODEL_PATH or
            Path(argv[0]).resolve() != (Path(sys.executable).parent / "vllm").resolve() or
            Path(argv[2]).resolve() != MODEL_PATH or
            option(argv, "--served-model-name") != MODEL or
            option(argv, "--logprobs-mode") != "raw_logprobs" or
            "--lora-modules" in argv or int(option(argv, "--pipeline-parallel-size")) != expected_workers):
        raise ValueError("QAT model, alias, or explicit raw logprobs mode differs")
    endpoint = urlsplit(base_url)
    if (endpoint.scheme != "http" or endpoint.hostname not in ("127.0.0.1", "localhost", "::1") or
            endpoint.path.rstrip("/") != "/v1" or option(argv, "--host") != endpoint.hostname or
            option(argv, "--port") != str(endpoint.port or 80)):
        raise ValueError("Live endpoint differs from server argv")
    if config.get("vllm_version") != vllm_version:
        raise ValueError("Installed vLLM version differs from server config")
    members = _members(cgroup_root / control_group.lstrip("/"))
    if main_pid not in members:
        raise ValueError("Unit main PID is outside its cgroup")
    processes = [_process(pid, proc_root) for pid in sorted(members)]
    if processes[[p["pid"] for p in processes].index(main_pid)]["argv"] != expected_proc_argv(argv):
        raise ValueError("Frontend argv differs from server config")
    for process in processes:
        if not any(row == f"0::{control_group}" or row.startswith(f"0::{control_group}/")
                   for row in process["cgroup"]):
            raise ValueError("Process cgroup membership differs from systemd")
    if _members(cgroup_root / control_group.lstrip("/")) != members:
        raise ValueError("Unit process set changed during capture")
    compute = _compute_map(compute_csv)
    expected = set(expected_uuids)
    if len(expected) != len(expected_uuids) or expected_workers < 1:
        raise ValueError("Expected GPU UUID/worker set is invalid")
    workers = {pid: uuid for pid, uuid in compute.items() if pid in members}
    if (len(workers) != expected_workers or set(workers.values()) != expected or
            any(uuid in expected and pid not in members for pid, uuid in compute.items()) or
            any(uuid not in expected for uuid in workers.values())):
        raise ValueError("Unexpected, missing, or unmapped GPU worker")
    source = {name: sha256(vllm_root / name) for name in SOURCE_FILES}
    if not isinstance(models_response.get("data"), list):
        raise ValueError("/models response missing")
    base = [row for row in models_response["data"] if row.get("id") == MODEL]
    if len(base) != 1 or Path(base[0].get("root", "")).resolve() != MODEL_PATH:
        raise ValueError("Served model alias or root differs")
    return {"schema_version": 1, "attestation_level": "process_and_configuration_only",
            "loaded_bytes_verified": False, "unit": unit, "control_group": control_group,
            "main_pid": main_pid, "processes": processes, "gpu_workers": workers,
            "expected_gpu_uuids": sorted(expected), "expected_worker_count": expected_workers,
            "server_config_sha256": sha256(config_path),
            "base_url": base_url,
            "server_argv_sha256": _digest(json.dumps(argv, separators=(",", ":")).encode()),
            "server_argv": argv, "logprobs_mode": "raw_logprobs",
            "served_alias": MODEL, "models_response": models_response,
            "vllm_version": vllm_version, "vllm_root": str(vllm_root.resolve()),
            "vllm_source_sha256": source}


def compare(before: dict, after: dict) -> dict:
    if before.get("loaded_bytes_verified") is not False or after.get("loaded_bytes_verified") is not False:
        raise ValueError("Unknown loaded-byte attestation state")
    before_stable = {key: value for key, value in before.items() if key != "models_response"}
    after_stable = {key: value for key, value in after.items() if key != "models_response"}
    if (before_stable != after_stable or
            stable_models_response(before.get("models_response", {})) !=
            stable_models_response(after.get("models_response", {}))):
        raise ValueError("Serving process, GPU worker, alias, source, or configuration changed")
    return {"status": "stable_process_configuration", "loaded_bytes_verified": False,
            "unit": before["unit"], "worker_count": len(before["gpu_workers"])}


def _unit_properties(unit: str) -> dict:
    result = subprocess.run(["systemctl", "--user", "show", unit,
                             "-p", "ControlGroup", "-p", "MainPID", "-p", "ActiveState"],
                            check=True, capture_output=True, text=True)
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    snap = sub.add_parser("capture")
    snap.add_argument("--server-config", required=True, type=Path)
    snap.add_argument("--base-url", required=True)
    snap.add_argument("--unit", required=True)
    snap.add_argument("--expected-gpu-uuid", action="append", required=True)
    snap.add_argument("--expected-workers", type=int, required=True)
    snap.add_argument("--output", required=True, type=Path)
    check = sub.add_parser("compare")
    check.add_argument("--before", required=True, type=Path)
    check.add_argument("--after", required=True, type=Path)
    check.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "capture":
        properties = _unit_properties(args.unit)
        spec = importlib.util.find_spec("vllm")
        if spec is None or not spec.submodule_search_locations:
            raise ValueError("Installed vLLM source unavailable")
        compute = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                  "--format=csv,noheader"], check=True, capture_output=True, text=True)
        record = capture(config_path=args.server_config, unit=args.unit,
                         control_group=properties["ControlGroup"], main_pid=int(properties["MainPID"]),
                         active_state=properties["ActiveState"], proc_root=Path("/proc"),
                         cgroup_root=Path("/sys/fs/cgroup"), compute_csv=compute.stdout,
                         expected_uuids=args.expected_gpu_uuid,
                         expected_workers=args.expected_workers,
                         vllm_root=Path(next(iter(spec.submodule_search_locations))),
                         vllm_version=importlib.metadata.version("vllm"),
                         models_response=models_at(args.base_url), base_url=args.base_url)
    else:
        record = compare(json.loads(args.before.read_text()), json.loads(args.after.read_text()))
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
