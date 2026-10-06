"""Parent launch, ready handshake and exact-owned BF16 learner monitor.

This program never approves its own draft, starts a serving model, or retries.
"""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
import qat_recomputed_serial_execution_v1 as contract
from lease_run import systemd_command
from sample_resource import sample

LAB, require, load, sha = contract.LAB, contract.require, contract.load, contract.sha
ADMISSIONS = LAB / "orchestration/recomputed_serial_learner_admissions_v1.json"


def utc():
    return datetime.now(timezone.utc).isoformat()


def create(path, value):
    temporary = path.with_name(path.name + ".publishing")
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # Complete bytes become visible without overwriting.
    finally:
        temporary.unlink()


def call(argv, timeout=15):
    return subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, check=True, timeout=timeout)


def show(unit):
    argv = ["systemctl", "--user", "show", unit]
    for name in ("ActiveState", "MainPID", "InvocationID", "ControlGroup", "MemorySwapCurrent", "ExecMainStatus", "Result", "CPUQuotaPerSecUSec", "MemoryMax"):
        argv += ["-p", name]
    return dict(line.split("=", 1) for line in call(argv).stdout.splitlines())


def process(pid):
    stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return {"ticks": int(stat[19]), "cpu_ticks": int(stat[11]) + int(stat[12]),
            "cgroup": Path(f"/proc/{pid}/cgroup").read_text()}


def start_cursor(unit):
    rows = call(["journalctl", "--user", "-u", unit, "-o", "json", "--no-pager"]).stdout.splitlines()
    starts = [x for x in (json.loads(line) for line in rows) if
        x.get("MESSAGE_ID") == "39f53479d3a045ac8e11786248231fbf" and x.get("MESSAGE", "").startswith(f"Started {unit} ")]
    require(len(starts) == 1 and starts[0].get("__CURSOR"), "Unique manager start cursor absent")
    return starts[0]["__CURSOR"]


def own(owner, fields=None):
    fields = show(owner["unit"]) if fields is None else fields
    require(fields.get("ActiveState") == "active" and fields.get("MainPID") == str(owner["main_pid"])
        and fields.get("InvocationID") == owner["invocation_id"]
        and fields.get("ControlGroup") == owner["control_group"], "Original unit/PID/invocation/cgroup changed")
    current = process(owner["main_pid"])
    require(current["ticks"] == owner["main_pid_start_ticks"]
        and owner["control_group"] in current["cgroup"], "Original PID start time/cgroup changed")
    return fields


def stop_owned(owner, reason, out):
    fields = show(owner["unit"])
    if fields["ActiveState"] in {"inactive", "failed"}:
        return
    own(owner, fields)
    if not (out / "stop_intent.json").exists():
        create(out / "stop_intent.json", {"utc": utc(), "reason": reason, "owner": owner})
    call(["systemctl", "--user", "stop", owner["unit"]], timeout=100)
    require(show(owner["unit"])["ActiveState"] in {"inactive", "failed"}, "Owned stop did not become terminal")


def owner_from_start(path, manifest):
    out = Path(manifest["resource_request"]["artifact_root"])
    start, launch = load(out / "main_start.json"), load(out / "launch.json")
    unit = "grpo-lab-" + manifest["id"].lower() + ".service"
    match = re.fullmatch(r"Running as unit: " + re.escape(unit) + r"; invocation ID: ([0-9a-f]{32})\n", launch.get("stderr", ""))
    require(launch.get("returncode") == 0 and launch.get("stdout") == "" and match
        and launch.get("argv") == systemd_command(manifest)
        and launch.get("source_sha256", {}).get(str(path.relative_to(ROOT))) == sha(path)
        and start.get("unit") == unit and start.get("invocation_id") == match.group(1)
        and start.get("manifest_sha256") == sha(path) and start.get("unit_start_cursor") == start_cursor(unit),
        "Original returned launcher/start receipt differs")
    state = load(LAB / "orchestration/state.json")
    leases = [x for x in state["active_lab_jobs"] if x["id"] == manifest["id"]]
    require(len(leases) == 1 and leases[0]["unit"] == unit
        and leases[0]["main_pid_at_launch"] == str(start["main_pid"])
        and leases[0]["gpu_uuids"] == contract.UUIDS
        and leases[0]["ports"] == [29676] and leases[0]["artifact_root"] == str(out), "Returned lease identity differs")
    for name, expected in manifest["package_source_sha256"].items():
        require(sha(out / "runtime_source_snapshot" / name) == expected, "Complete runtime source archive differs")
    return start


def recover_launch_owner(path, manifest):
    """Recover this returned attempt before readiness, without claiming execution."""
    out = Path(manifest["resource_request"]["artifact_root"])
    if (out / "main_start.json").is_file():
        return owner_from_start(path, manifest)
    launch = load(out / "launch.json")
    unit = "grpo-lab-" + manifest["id"].lower() + ".service"
    match = re.fullmatch(r"Running as unit: " + re.escape(unit) + r"; invocation ID: ([0-9a-f]{32})\n", launch.get("stderr", ""))
    require(match and launch.get("returncode") == 0 and launch.get("argv") == systemd_command(manifest)
        and launch.get("source_sha256", {}).get(str(path.relative_to(ROOT))) == sha(path), "Recovery returned launcher differs")
    fields = show(unit)
    require(fields["InvocationID"] == match.group(1) and fields["ActiveState"] == "active", "Recovery invocation already changed or terminal")
    pid = int(fields["MainPID"])
    lease = [x for x in load(LAB / "orchestration/state.json")["active_lab_jobs"] if x["id"] == manifest["id"]]
    require(len(lease) == 1 and lease[0]["unit"] == unit and lease[0]["main_pid_at_launch"] == str(pid), "Recovery lease PID differs")
    owner = {"unit": unit, "main_pid": pid, "main_pid_start_ticks": process(pid)["ticks"],
        "invocation_id": match.group(1), "control_group": fields["ControlGroup"], "manifest_sha256": sha(path)}
    own(owner, fields)
    create(out / "pre_ready_recovered_owner.json", {"owner": owner, "utc": utc(),
        "scope": "First recovery observation only; no worker release or scientific start attestation"})
    return owner


def wait_file(path, seconds, owner=None):
    deadline = time.monotonic() + seconds
    while not path.is_file():
        if owner is not None:
            own(owner)
        require(time.monotonic() < deadline, f"Readiness receipt timeout: {path.name}")
        time.sleep(.1)
    return load(path)


def write_admission(path, manifest, owner, approved):
    with (LAB / "orchestration/lease.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        own(owner)
        registry = load(ADMISSIONS) if ADMISSIONS.exists() else {"schema_version": 1,
            "kind": "recomputed_serial_learner_admissions_v1", "admissions": {}}
        require(registry.get("kind") == "recomputed_serial_learner_admissions_v1", "Parent admission registry differs")
        output = str((Path(manifest["resource_request"]["artifact_root"]) / "checkpoint").resolve())
        if approved:
            require(output not in registry["admissions"], "An output admission already exists")
            registry["admissions"][output] = {"status": "approved", "run_id": manifest["id"],
                "unit": owner["unit"], "invocation_id": owner["invocation_id"],
                "source_sha256": manifest["learner_source_sha256"],
                "package_source_sha256": manifest["package_source_sha256"],
                "runtime_contract": manifest["runtime_contract"], "prerequisites": manifest["prerequisites"],
                "independent_review": manifest["independent_review"], "launcher_manifest_path": str(path),
                "launcher_manifest_sha256": sha(path)}
        elif output in registry["admissions"]:
            registry["admissions"][output]["status"] = "revoked_before_ready"
        temporary = ADMISSIONS.with_suffix(".json.tmp")
        create(temporary, registry)
        os.replace(temporary, ADMISSIONS)


def launch(path):
    manifest = contract.validate(path, execution=True)
    out = Path(manifest["resource_request"]["artifact_root"])
    require(out.stat().st_uid == os.getuid() and out.stat().st_mode & 0o777 == 0o700, "Private owned artifact root required")
    require(not any((out / name).exists() for name in
        ("launch.json", "lease_invocation.json", "main_start.json", "parent_ready.json", "monitor_terminal.json", "zero_variance_skip.json")), "Execution already attempted")
    rollouts_path = manifest["inputs"]["rollouts"]
    records = load(rollouts_path)
    require(sha(rollouts_path) == manifest["runtime_contract"]["prepared_sha256"], "Prepared bytes changed before skip decision")
    if len({record["reward"] for record in records}) == 1:
        create(out / "zero_variance_skip.json", {"status": "zero_variance_skip", "utc": utc(),
            "prepared_sha256": sha(rollouts_path), "manifest_sha256": sha(path), "GPU_lease_issued": False,
            "model_loaded": False, "optimizer_steps": 0})
        print(json.dumps({"status": "zero_variance_skip", "GPU_lease_issued": False}))
        return
    require(not load(LAB / "orchestration/state.json")["active_lab_jobs"], "Exclusive six-GPU admission conflicts with a live lease")
    initial = show("grpo-lab-" + manifest["id"].lower() + ".service")
    require(initial["ActiveState"] == "inactive" and initial["MainPID"] == "0" and not initial["InvocationID"], "Single-use unit is not fresh")
    require(not call(["docker", "ps", "--format", "{{.ID}}"]).stdout.strip(), "Unmeasured concurrent Docker workload")
    available = int(next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))) / 1024**2
    require(available >= 161, "Fresh host headroom below main120+monitor1+reserve40 GiB request")
    create(out / "parent_headroom.json", {"utc": utc(), "host_memavailable_gib": available,
        "manifest_sha256": sha(path), "source_sha256": manifest["package_source_sha256"]})
    lease_command = ["/usr/bin/python3", str(LAB / "orchestration/lease_run.py"), str(path)]
    owner, monitor_owner, admitted = None, None, False
    try:
        result = call(lease_command, timeout=60)
        create(out / "lease_invocation.json", {"utc": utc(), "argv": lease_command,
            "stdout": result.stdout, "stderr": result.stderr, "returncode": result.returncode})
        lease = json.loads(result.stdout)
        wait_file(out / "main_start.json", manifest["controls"]["ready_timeout_seconds"])
        owner = owner_from_start(path, manifest)
        require(lease["main_pid_at_launch"] == str(owner["main_pid"]), "Outer lease PID differs")
        own(owner)
        # Reserve the complete 17-CPU/161-GiB envelope. Before support starts,
        # reduce the main unit to 16 CPUs/160 GiB, leaving support 1 CPU/1 GiB.
        call(["systemctl", "--user", "set-property", "--runtime", owner["unit"],
              "CPUQuota=1600%", "MemoryMax=171798691840"])
        observed = own(owner)
        require(observed.get("CPUQuotaPerSecUSec") == "16s" and observed.get("MemoryMax") == "171798691840",
            "Main/support resource partition not applied")
        create(out / "parent_resource_partition.json", {"utc": utc(), "owner": owner,
            "main_unit_properties": observed, "support_cpu_quota_percent": 100, "support_memory_max_bytes": 1073741824})
        monitor_unit = owner["unit"].removesuffix(".service") + "-monitor.service"
        argv = ["systemd-run", "--user", f"--unit={monitor_unit}", "--property=Restart=no",
            "--property=KillMode=control-group", "--property=RuntimeMaxSec=7380", "--property=TimeoutStopSec=90",
            "--property=CPUQuota=100%", "--property=MemoryMax=1073741824", "--property=MemorySwapMax=0",
            f"--property=StandardOutput=append:{out / 'monitor.log'}", f"--property=StandardError=append:{out / 'monitor.log'}",
            "/usr/bin/python3", str(Path(__file__)), "--manifest", str(path), "--monitor"]
        result = call(argv)
        create(out / "monitor_launch.json", {"argv": argv, "stdout": result.stdout, "stderr": result.stderr, "returncode": result.returncode})
        match = re.fullmatch(r"Running as unit: " + re.escape(monitor_unit) + r"; invocation ID: ([0-9a-f]{32})\n", result.stderr)
        require(match and not result.stdout, "Monitor returned invocation differs")
        shown = show(monitor_unit)
        require(shown.get("CPUQuotaPerSecUSec") == "1s" and shown.get("MemoryMax") == "1073741824",
            "Monitor resource partition differs")
        monitor_owner = {"unit": monitor_unit, "main_pid": int(shown["MainPID"]),
            "main_pid_start_ticks": process(int(shown["MainPID"]))["ticks"],
            "invocation_id": match.group(1), "control_group": shown["ControlGroup"]}
        own(monitor_owner, shown)
        ready = wait_file(out / "monitor_ready.json", manifest["controls"]["ready_timeout_seconds"], owner)
        require(ready["monitor_owner"] == monitor_owner
            and ready["owner"] == owner and ready["manifest_sha256"] == sha(path), "Monitor readiness/source differs")
        own(monitor_owner)
        write_admission(path, manifest, owner, True)
        admitted = True
        create(out / "parent_ready.json", {"utc": utc(), "owner": owner, "manifest_sha256": sha(path),
            "monitor_ready_sha256": sha(out / "monitor_ready.json"), "admission_registry_sha256": sha(ADMISSIONS)})
        print(json.dumps({"status": "released_one_execution", "owner": owner, "manifest_sha256": sha(path)}))
    except Exception as error:
        # Recover only this attempt's returned invocation, never a same-name unit.
        if owner is None and (out / "launch.json").is_file():
            owner = recover_launch_owner(path, manifest)
        create(out / "parent_launch_failure.json", {"utc": utc(), "error": f"{type(error).__name__}: {error}", "owner": owner})
        if owner is not None:
            if admitted:
                write_admission(path, manifest, owner, False)
            stop_owned(owner, "parent_readiness_failure", out)
        if monitor_owner is not None:
            stop_owned(monitor_owner, "parent_readiness_failure", out)
        raise


def executor(path):
    manifest = contract.validate(path, execution=True)
    out = Path(manifest["resource_request"]["artifact_root"])
    unit = "grpo-lab-" + manifest["id"].lower() + ".service"
    row, pid = show(unit), os.getpid()
    current = process(pid)
    owner = {"unit": unit, "main_pid": pid, "main_pid_start_ticks": current["ticks"],
        "invocation_id": os.environ.get("INVOCATION_ID"), "control_group": row["ControlGroup"],
        "manifest_sha256": sha(path), "unit_start_cursor": start_cursor(unit)}
    require(re.fullmatch(r"[0-9a-f]{32}", owner["invocation_id"] or ""), "Original invocation absent")
    own(owner, row)
    snapshot = out / "runtime_source_snapshot"
    snapshot.mkdir()
    for name, expected in manifest["package_source_sha256"].items():
        data = (ROOT / name).read_bytes()
        require(contract.hashlib.sha256(data).hexdigest() == expected, "Source changed during runtime archive")
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
        target.chmod(0o400)
    create(out / "main_start.json", owner)
    ready = wait_file(out / "parent_ready.json", 60, owner)
    require(ready["owner"] == owner and ready["manifest_sha256"] == sha(path)
        and ready["monitor_ready_sha256"] == sha(out / "monitor_ready.json")
        and ready["admission_registry_sha256"] == sha(ADMISSIONS), "Parent ready/admission identity differs")
    own(load(out / "monitor_ready.json")["monitor_owner"])
    code = call_worker(manifest["learner_command"])
    create(out / "main_exit.json", {"owner": owner, "returncode": code, "utc": utc()})
    return code


def call_worker(argv):
    return subprocess.run(argv, cwd=ROOT, check=False).returncode


def check_workers(out, owner):
    progress = []
    for path in sorted(out.glob("worker_start_rank*.json")):
        worker = load(path)
        require(worker["invocation_id"] == owner["invocation_id"] and worker["rank"] in range(6)
            and worker["gpu_uuid"] == contract.UUIDS[worker["rank"]]
            and worker["manifest_sha256"] == owner["manifest_sha256"], "Worker source/UUID/invocation differs")
        exit_path = out / f"worker_exit_rank{worker['rank']}.json"
        if exit_path.is_file():
            require(load(exit_path)["worker"] == worker, "Worker exit identity differs")
            continue
        current = process(worker["worker_pid"])
        require(current["ticks"] == worker["worker_start_ticks"] and owner["control_group"] in current["cgroup"], "Worker PID reuse or cgroup differs")
        progress.append((worker["rank"], current["cpu_ticks"]))
    return progress


def check_compute(out, owner, rows):
    workers = {w["gpu_uuid"]: w for w in (load(p) for p in out.glob("worker_start_rank*.json"))}
    seen = set()
    for uuid, pid in rows:
        if uuid not in contract.UUIDS:
            continue
        require(uuid not in seen and uuid in workers and workers[uuid]["worker_pid"] == int(pid),
            "Selected GPU has an unbound or duplicate compute process")
        current = process(int(pid))
        require(current["ticks"] == workers[uuid]["worker_start_ticks"] and owner["control_group"] in current["cgroup"],
            "Selected GPU compute process changed ownership")
        seen.add(uuid)


def resource_gate(row, fields, free_mib):
    require(fields.get("MemorySwapCurrent") in {"0", "0B"}
        and row["host_memory"]["MemAvailable_kib"] >= 40 * 1024**2
        and row["disk_free_bytes"] >= 100 * 1024**3
        and set(free_mib) == set(contract.UUIDS) and min(free_mib.values()) >= 2048,
        "Host/disk/swap/GPU reserve breached")


def terminal(path, manifest, owner, fields):
    out = Path(manifest["resource_request"]["artifact_root"])
    require(fields["ActiveState"] in {"inactive", "failed"} and fields["MainPID"] == "0"
        and not fields["ControlGroup"], "Original unit/cgroup still live")
    try:
        require(process(owner["main_pid"])["ticks"] != owner["main_pid_start_ticks"], "Original process still live")
    except FileNotFoundError:
        pass
    cgroup = Path("/sys/fs/cgroup") / owner["control_group"].lstrip("/")
    require(not cgroup.exists() or not any(p.read_text().strip() for p in cgroup.rglob("cgroup.procs")), "Owned cgroup has survivors")
    apps = call(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"]).stdout.splitlines()
    require(not any(x.split(",")[0].strip() in contract.UUIDS for x in apps), "Selected GPUs still have compute processes")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 29676))
    success = fields["ExecMainStatus"] == "0" and fields["Result"] == "success" and not (out / "stop_intent.json").exists()
    rank_links = []
    target_qualified = False
    if success:
        exit_record = load(out / "main_exit.json")
        require(exit_record["owner"] == owner and exit_record["returncode"] == 0, "Original main exit differs")
        runtime = manifest["runtime_contract"]
        mode = "backward" if runtime["backward_only"] else "update"
        lengths = []
        for rank in range(6):
            p = out / "checkpoint" / f"{mode}-rank{rank}.json"
            report, worker = load(p), load(out / f"worker_start_rank{rank}.json")
            require(report["rank"] == rank and report["gpu_uuid"] == contract.UUIDS[rank]
                and report["worker_pid"] == worker["worker_pid"] and report["worker_start_ticks"] == worker["worker_start_ticks"]
                and report["invocation_id"] == owner["invocation_id"] and owner["control_group"] in report["worker_cgroup"]
                and report["source_sha256"] == manifest["learner_source_sha256"] and report["runtime_contract"] == runtime
                and report["optimizer_steps"] == int(not runtime["backward_only"])
                and math_finite_positive(report["grad_norm"]) and math_finite_positive(report["backward_seconds"])
                and report["allocator_peak_bytes"] <= manifest["resource_request"]["per_gpu_allocator_cap_gib_by_index"][rank] * 1024**3
                and report["parity"]["mean_abs_error"] <= .02 and report["parity"]["max_abs_error"] <= .10,
                "Raw six-rank completion or unchanged gate differs")
            rank_links.append({"path": str(p), "sha256": sha(p)})
            lengths.append(report["maximum_real_segment_tokens"])
            trace = load(out / f"first_backward_trace_rank{rank}.json")
            require(trace["worker"] == worker and trace["cuda_initialized"] is True, "Actual first-backward trace identity differs")
            import gemma_tiled_kernel_probe_v1 as kernel
            kernel.require_tiled_trace(trace["operator_counts"], (trace["sequence_tokens"] + 1023) // 1024)
        target_qualified = min(lengths) >= runtime["maximum_segment_tokens"]
        if not runtime["backward_only"]:
            metadata = load(out / "checkpoint/training_state.json")
            require(metadata["source_sha256"] == manifest["learner_source_sha256"] and metadata["runtime_contract"] == runtime,
                "Update checkpoint source/runtime differs")
            require(set(metadata["rank_state_sha256"]) == {str(i) for i in range(6)}, "Six optimizer/RNG states are required")
            for rank, links in metadata["rank_state_sha256"].items():
                for name, expected in links.items():
                    require(sha(out / "checkpoint" / f"{name}-rank{rank}.pt") == expected, "Optimizer/RNG state differs")
    reconcile = call(["/usr/bin/python3", str(LAB / "orchestration/reconcile.py")]).stdout
    journal = call(["journalctl", "--user", "-u", owner["unit"], "-o", "json", "--no-pager"]).stdout
    with (out / "terminal_unit_journal.jsonl").open("x") as stream:
        stream.write(journal)
    artifacts = {str(p.relative_to(out)): sha(p) for p in out.iterdir() if p.is_file() and p.name != "monitor.log"}
    if (out / "checkpoint").is_dir():
        artifacts.update({str(p.relative_to(out)): sha(p) for p in (out / "checkpoint").iterdir() if p.is_file()})
    create(out / "monitor_terminal.json", {"kind": "qat_recomputed_serial_terminal_v1", "observed_utc": utc(),
        "status": (("backward_complete" if manifest["runtime_contract"]["backward_only"] else "update_complete") if success else "failed_execution_unqualified"),
        "owner": owner, "terminal_unit_properties": fields, "manifest_sha256": sha(path),
        "learner_source_sha256": manifest["learner_source_sha256"], "package_source_sha256": manifest["package_source_sha256"],
        "runtime_contract": manifest["runtime_contract"], "rank_reports": rank_links,
        "target_length_qualified": target_qualified, "selected_gpu_compute_clear": True, "port29676_free": True,
        "owned_process_cgroup_clear": True, "lease_reconciliation": json.loads(reconcile),
        "artifact_sha256": artifacts,
        "qualification_scope": "Raw backward/update completion and measured segment ceiling only; held-out quality, D2H-copy lifetime, server sync and distributed resume still need their actual evidence."})


def math_finite_positive(value):
    return isinstance(value, (int, float)) and contract.math.isfinite(value) and value > 0


def monitor(path):
    manifest = contract.validate(path)
    require(manifest["inputs_bound"] is True and manifest["status"] == "approved_for_one_bounded_execution",
        "Monitor execution is not admitted")
    contract.reviewed_inputs(manifest)
    out = Path(manifest["resource_request"]["artifact_root"])
    owner = owner_from_start(path, manifest)
    own(owner)
    monitor_unit = owner["unit"].removesuffix(".service") + "-monitor.service"
    shown, pid = show(monitor_unit), os.getpid()
    mine = {"unit": monitor_unit, "main_pid": pid, "main_pid_start_ticks": process(pid)["ticks"],
        "invocation_id": os.environ["INVOCATION_ID"], "control_group": shown["ControlGroup"]}
    own(mine, shown)
    first = sample(set(contract.UUIDS), owner["unit"])
    create(out / "monitor_ready.json", {"owner": owner, "monitor_owner": mine,
        "manifest_sha256": sha(path), "first_telemetry": first, "utc": utc()})
    previous, last_progress = [], time.monotonic()
    while True:
        fields = show(owner["unit"])
        if fields["ActiveState"] in {"inactive", "failed"}:
            terminal(path, manifest, owner, fields)
            return
        own(owner, fields)
        try:
            require(sha(path) == owner["manifest_sha256"], "Runtime manifest changed")
            for name, expected in manifest["package_source_sha256"].items():
                require(sha(ROOT / name) == expected, "Pinned package source changed during execution")
            row = sample(set(contract.UUIDS), owner["unit"])
            progress = check_workers(out, owner)
            apps = [(u.strip(), p.strip()) for u, p in (x.split(",") for x in
                call(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"]).stdout.splitlines())]
            check_compute(out, owner, apps)
            free = dict((x.strip(), int(y)) for x, y in (line.split(",") for line in
                call(["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"]).stdout.splitlines()) if x.strip() in contract.UUIDS)
            resource_gate(row, fields, free)
            if progress != previous or any(float(g["utilization.gpu"]) > 0 for g in row["gpu"]):
                last_progress = time.monotonic()
            previous = progress
            require(time.monotonic() - last_progress <= 600, "No worker CPU/GPU progress for 600 seconds")
            with (out / "telemetry.jsonl").open("a") as stream:
                stream.write(json.dumps({**row, "original_owner": owner, "worker_cpu_ticks": progress}) + "\n")
        except Exception as error:
            stop_owned(owner, f"monitor_gate:{type(error).__name__}:{error}", out)
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("dry-run", "launch", "executor", "monitor"):
        modes.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    path = args.manifest.resolve()
    if args.dry_run:
        manifest = contract.validate(path)
        print(json.dumps({"status": "source_control_draft_only", "inputs_bound": manifest["inputs_bound"],
            "control_sha256": manifest["control_sha256"], "gpu_admitted": False, "learner_launched": False}))
    elif args.launch:
        launch(path)
    elif args.executor:
        return executor(path)
    else:
        monitor(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
