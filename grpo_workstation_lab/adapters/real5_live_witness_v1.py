"""Read-only, fail-closed unit/socket/worker and Docker witnesses for REAL5.

This binds live processes and configuration, never resident model tensor bytes.
No process, service, socket, or container is modified by this module.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit

from server_identity import MODEL, MODEL_PATH, expected_proc_argv
from server_worker_identity import _members, _process, _compute_map


_UUID = re.compile(r"GPU-[A-Za-z0-9-]+\Z")
_NAME = re.compile(r"(?:agent|verify)-\d+-fastapi_14301\Z")
_PID = re.compile(r"pid=(\d+)")


def _properties(text):
    result = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
    if result.get("ActiveState") != "active" or not result.get("InvocationID"):
        raise ValueError("unit inactive or InvocationID missing")
    cgroup = result.get("ControlGroup", "")
    if not cgroup.startswith("/") or ".." in Path(cgroup).parts:
        raise ValueError("unit cgroup invalid")
    pid = int(result.get("MainPID", "0"))
    if pid <= 1:
        raise ValueError("unit MainPID missing")
    return result, cgroup, pid


def _socket_owner(ss_text, *, host, port):
    rows = [line for line in ss_text.splitlines() if line.strip()]
    owners = set()
    matched = 0
    for row in rows:
        parts = row.split()
        if len(parts) < 5 or parts[0] != "LISTEN":
            raise ValueError("ambiguous ss listener row")
        local = parts[3]
        if local not in (f"{host}:{port}", f"[{host}]:{port}"):
            continue
        matched += 1
        found = _PID.findall(row)
        if len(found) != 1:
            raise ValueError("socket owner PID missing or ambiguous")
        owners.add(int(found[0]))
    if matched != 1 or len(owners) != 1:
        raise ValueError("exact local listener/owner missing or ambiguous")
    return owners.pop()


class ServiceWitness:
    """Call before/after each attempt; first call pins all three workers."""

    def __init__(self, *, unit, config_path, base_url, expected_gpu_uuids,
                 proc_root=Path("/proc"), cgroup_root=Path("/sys/fs/cgroup"),
                 command=None):
        if len(expected_gpu_uuids) != 3 or len(set(expected_gpu_uuids)) != 3 or not all(
                _UUID.fullmatch(x) for x in expected_gpu_uuids):
            raise ValueError("three unique GPU UUIDs required")
        self.unit, self.config_path, self.base_url = unit, Path(config_path), base_url
        self.expected_gpu_uuids = set(expected_gpu_uuids)
        self.proc_root, self.cgroup_root = Path(proc_root), Path(cgroup_root)
        self.command = command or self._command
        self.first_full_binding = None

    @staticmethod
    def _command(argv):
        return subprocess.check_output(argv, text=True, timeout=5)

    def __call__(self):
        parsed = urlsplit(self.base_url)
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "::1") or parsed.path.rstrip("/") != "/v1" or not parsed.port:
            raise ValueError("exact loopback endpoint required")
        config_bytes = self.config_path.read_bytes()
        config = json.loads(config_bytes)
        argv = config.get("argv")
        if not isinstance(argv, list) or not all(isinstance(x, str) for x in argv):
            raise ValueError("server argv missing")
        def option(name):
            if argv.count(name) != 1 or argv.index(name) + 1 >= len(argv):
                raise ValueError(f"server {name} missing/duplicate")
            return argv[argv.index(name) + 1]
        if (len(argv) < 3 or Path(argv[2]).resolve() != MODEL_PATH
                or Path(config.get("model_path", "")).resolve() != MODEL_PATH
                or option("--served-model-name") != MODEL or
                option("--host") != parsed.hostname or option("--port") != str(parsed.port)
                or option("--pipeline-parallel-size") != "3" or
                option("--logprobs-mode") != "raw_logprobs" or
                "--enable-lora" not in argv or option("--max-lora-rank") != "32" or
                "--lora-modules" in argv):
            raise ValueError("server endpoint/PP3/adapter/raw mode mismatch")
        props, cgroup, main_pid = _properties(self.command([
            "systemctl", "--user", "show", self.unit, "-p", "ActiveState",
            "-p", "ControlGroup", "-p", "InvocationID", "-p", "MainPID"]))
        members = _members(self.cgroup_root / cgroup.lstrip("/"))
        if main_pid not in members:
            raise ValueError("MainPID outside unit cgroup")
        main = _process(main_pid, self.proc_root)
        if main["argv"] != expected_proc_argv(argv):
            raise ValueError("live main command differs from frozen config")
        compute = _compute_map(self.command([
            "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"]))
        if any(pid in members and uuid not in self.expected_gpu_uuids
               for pid, uuid in compute.items()):
            raise ValueError("unexpected GPU worker in service cgroup")
        workers = []
        for uuid in sorted(self.expected_gpu_uuids):
            pids = [pid for pid, found_uuid in compute.items() if found_uuid == uuid]
            if len(pids) != 1 or pids[0] not in members:
                raise ValueError("missing/ambiguous selected GPU worker")
            worker = _process(pids[0], self.proc_root)
            if not any(row == f"0::{cgroup}" or row.startswith(f"0::{cgroup}/")
                       for row in worker["cgroup"]):
                raise ValueError("worker outside unit cgroup")
            workers.append({"uuid": uuid, "pid": pids[0], "start_ticks": worker["start_ticks"],
                            "cgroup": worker["cgroup"], "cmdline_sha256": worker["cmdline_sha256"]})
        if _members(self.cgroup_root / cgroup.lstrip("/")) != members:
            raise ValueError("unit membership changed during witness")
        owner = _socket_owner(self.command(["ss", "-H", "-ltnp", f"( sport = :{parsed.port} )"]),
                              host=parsed.hostname, port=parsed.port)
        if owner != main_pid:
            raise ValueError("endpoint owner differs from unit MainPID")
        full = {"unit": self.unit, "invocation_id": props["InvocationID"],
                "main_pid": main_pid, "main_start_ticks": main["start_ticks"],
                "main_cmdline_sha256": main["cmdline_sha256"], "cgroup": cgroup,
                "workers": workers, "endpoint_owner_pid": owner,
                "config_sha256": hashlib.sha256(config_bytes).hexdigest(), "port": parsed.port,
                "adapter_request": None}
        if self.first_full_binding is None:
            self.first_full_binding = full
        elif full != self.first_full_binding:
            raise ValueError("live service/three-worker binding changed")
        # Controller v1 expects one worker scalar. All three are independently
        # latched and compared above; the full array remains in this receipt.
        first = workers[0]
        return {**full, "observed_live": True, "worker_uuid": first["uuid"],
                "worker_pid": first["pid"], "worker_start_ticks": first["start_ticks"],
                "resident_weight_identity_verified": False}


class DockerWitness:
    """Read-only container inventory; exact group mount proves ownership."""

    def __init__(self, command=None):
        self.command = command or ServiceWitness._command

    def __call__(self, group_dir):
        group = Path(group_dir).resolve()
        ids = [row.strip() for row in self.command(["docker", "ps", "-aq", "--no-trunc"]).splitlines()
               if row.strip()]
        if len(ids) != len(set(ids)) or any(not re.fullmatch(r"[0-9a-f]{64}", x) for x in ids):
            raise ValueError("Docker inventory ambiguous")
        if not ids:
            return True
        inspected = json.loads(self.command(["docker", "inspect", *ids]))
        if not isinstance(inspected, list) or len(inspected) != len(ids):
            raise ValueError("Docker inspect inventory incomplete")
        seen = set()
        for item in inspected:
            cid = item.get("Id")
            if cid not in ids or cid in seen:
                raise ValueError("Docker inspect IDs changed/duplicated")
            seen.add(cid)
            name = str(item.get("Name", "")).lstrip("/")
            mounts = item.get("Mounts")
            if not isinstance(mounts, list):
                raise ValueError("Docker mounts missing")
            sources = []
            for mount in mounts:
                source = mount.get("Source")
                if not isinstance(source, str) or not source.startswith("/"):
                    raise ValueError("Docker mount source ambiguous")
                sources.append(Path(source).resolve())
            owned = any(path == group or group in path.parents for path in sources)
            plausible = bool(_NAME.fullmatch(name))
            if plausible and not owned:
                raise ValueError("task-named Docker container has ambiguous group ownership")
            if owned:
                return False
        if seen != set(ids):
            raise ValueError("Docker inventory changed")
        return True
