"""Same tiled CUDA arithmetic, with review-bound sources and bounded ownership."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from types import FunctionType

import gemma_tiled_kernel_probe_v1 as prior

ROOT, LAB = prior.ROOT, prior.LAB
RUN_ID = "GEMMATILEDKERNEL2"
OUT = LAB / "experiments" / RUN_ID
MANIFEST = OUT / "manifest.json"
CANDIDATE = OUT / "candidate_manifest.json"
UNIT = "grpo-lab-gemmatiledkernel2.service"
CASES, SEED, GATE, GPU_UUIDS = prior.CASES, prior.SEED, prior.GATE, prior.GPU_UUIDS
TORCH_GIT, sha = prior.TORCH_GIT, prior.sha
REQUEST = dict(prior.REQUEST, artifact_root=str(OUT))
COMMAND = prior.COMMAND[:-2] + [str(Path(__file__)), "--execute"]
SOURCE_FILES = prior.SOURCE_FILES | {
    "grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v2.py",
    "grpo_workstation_lab/orchestration/gemma_tiled_kernel_launch_v2.py",
    "grpo_workstation_lab/orchestration/lease_run.py",
    "grpo_workstation_lab/tests/test_gemma_tiled_kernel_probe_v2.py",
}
CGROUP_ROOT = Path("/sys/fs/cgroup")
PROC = Path("/proc")


def load(path):
    return json.loads(Path(path).read_text())


def require(value, message):
    if not value:
        raise ValueError(message)


def control_sha(manifest):
    payload = {k: v for k, v in manifest.items() if k not in
               {"status", "admission", "independent_review", "control_sha256"}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def draft():
    manifest = copy.deepcopy(load(prior.MANIFEST))
    manifest.update(id=RUN_ID, resource_request=REQUEST, command=COMMAND,
        status="cpu_candidate_pending_independent_review",
        admission="candidate_pending_independent_review", independent_review=None,
        ownership_contract="original_parent_identity_effective_bounds_v2",
        code_sha256={p: sha(ROOT / p) for p in sorted(SOURCE_FILES)})
    manifest["control_sha256"] = control_sha(manifest)
    return manifest


def validate(manifest, execute=False):
    # Reuse the exact frozen case/seed/geometry/numerical contract with the
    # explicit v2 constants; the v1 approval check is deliberately not reused.
    scope = dict(prior.__dict__, RUN_ID=RUN_ID, REQUEST=REQUEST, COMMAND=COMMAND,
                 SOURCE_FILES=SOURCE_FILES, ROOT=ROOT, LAB=LAB, sha=sha)
    FunctionType(prior.validate.__code__, scope)(manifest, False)
    require(manifest.get("ownership_contract") == "original_parent_identity_effective_bounds_v2"
        and manifest.get("control_sha256") == control_sha(manifest), "Candidate control digest differs")
    if execute:
        link = manifest.get("independent_review") or {}
        path = Path(link.get("artifact_path", ""))
        require(manifest.get("admission") == "approved_after_independent_review"
            and link.get("decision") == "approved" and path.is_file()
            and path.resolve().is_relative_to(LAB / "reports")
            and sha(path) == link.get("artifact_sha256"), "Independent exact-byte review absent or changed")
        report, candidate = load(path), load(CANDIDATE)
        require(report.get("decision") == "approved"
            and report.get("approval_marker") == "APPROVED_GEMMATILEDKERNEL2"
            and report.get("run_id") == RUN_ID
            and report.get("candidate_manifest_sha256") == sha(CANDIDATE)
            and report.get("control_sha256") == control_sha(candidate) == manifest["control_sha256"]
            and report.get("code_sha256") == candidate.get("code_sha256") == manifest["code_sha256"],
            "Independent review does not bind the exact candidate and complete source map")


def unit_fields():
    names = ["MainPID", "InvocationID", "ActiveState", "ControlGroup", "CPUQuotaPerSecUSec",
             "MemoryMax", "MemorySwapMax", "RuntimeMaxUSec", "TimeoutStopUSec",
             "KillMode", "Restart", "NRestarts"]
    text = subprocess.run(["systemctl", "--user", "show", UNIT,
        *[f"--property={name}" for name in names]], capture_output=True, text=True, check=True).stdout
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def process_identity(pid, cgroup):
    base = PROC / str(pid)
    require(base.joinpath("cgroup").read_text().strip() == "0::" + cgroup,
            "Main process is outside the original cgroup")
    command = base.joinpath("cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    require(command == COMMAND[-3:], "Main process command differs")
    stat = base.joinpath("stat").read_text()
    return int(stat[stat.rfind(")") + 2:].split()[19])


def launch_argv(manifest):
    # Bind and call the actual pinned launcher, rather than a second command builder.
    import importlib.util
    spec = importlib.util.spec_from_file_location("tiled_v2_lease", LAB / "orchestration/lease_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.systemd_command(manifest)


def owned_lease(manifest_sha):
    require(os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "0,2", "Exact visible GPU mapping required")
    deadline = time.monotonic() + 10
    while True:
        state = load(LAB / "orchestration/state.json")
        rows = [x for x in state["active_lab_jobs"] if x["id"] == RUN_ID]
        if rows and (OUT / "original_runtime_identity.json").is_file():
            break
        require(time.monotonic() < deadline, "Own original identity/lease did not arrive within ten seconds")
        time.sleep(.1)
    expected = {"unit": UNIT, "gpu_uuids": GPU_UUIDS, "ports": [], "docker_slots": 0,
        "artifact_root": str(OUT), "cpu_threads": 2, "host_ram_peak_gib_estimate": 2,
        "host_ram_reserve_gib": 32, "timeout_seconds": 300, "main_pid_at_launch": str(os.getpid())}
    require(len(rows) == 1 and all(rows[0].get(k) == v for k, v in expected.items()),
            "Complete original lease differs")
    launch, original, fields = load(OUT / "launch.json"), load(OUT / "original_runtime_identity.json"), unit_fields()
    invocation = re.search(r"invocation ID: ([0-9a-f]{32})", launch["stderr"])
    cgroup = f"/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{UNIT}"
    bounds = {"CPUQuotaPerSecUSec": "2s", "MemoryMax": str(34 * 2**30), "MemorySwapMax": "0",
        "RuntimeMaxUSec": "5min", "TimeoutStopUSec": "1min 30s", "KillMode": "control-group",
        "Restart": "no", "NRestarts": "0"}
    require(fields.get("ActiveState") == "active" and fields.get("MainPID") == str(os.getpid())
        and fields.get("ControlGroup") == cgroup and invocation is not None
        and fields.get("InvocationID") == invocation.group(1)
        and all(fields.get(k) == v for k, v in bounds.items()), "Original unit identity or effective bounds differ")
    manifest = load(MANIFEST)
    require(launch.get("returncode") == 0 and launch.get("argv") == launch_argv(manifest)
        and launch["source_sha256"].get(str(MANIFEST.relative_to(ROOT))) == manifest_sha,
        "Original bounded launcher snapshot differs")
    ticks = process_identity(os.getpid(), cgroup)
    identity = {"main_pid": os.getpid(), "main_start_ticks": ticks,
        "invocation_id": fields["InvocationID"], "cgroup": cgroup,
        "manifest_sha256": manifest_sha, "control_sha256": manifest["control_sha256"]}
    require(all(original.get(k) == v for k, v in identity.items()) and original.get("unit") == UNIT,
            "Parent original process start identity differs")
    admission = load(OUT / "parent_admission.json")
    require(admission.get("manifest_sha256") == manifest_sha
        and admission.get("control_sha256") == manifest["control_sha256"]
        and admission.get("code_sha256") == manifest["code_sha256"], "Parent admission source/control differs")
    for name, digest in manifest["code_sha256"].items():
        require(sha(ROOT / name) == digest and sha(OUT / "parent_source_snapshot" / name) == digest,
                "Complete parent source snapshot differs")
    group = CGROUP_ROOT / cgroup.lstrip("/")
    require(group.joinpath("memory.max").read_text().strip() == str(34 * 2**30)
        and group.joinpath("memory.swap.max").read_text().strip() == "0", "Effective memory cgroup bounds differ")
    quota, period = group.joinpath("cpu.max").read_text().split()
    require(quota != "max" and int(quota) == 2 * int(period), "Effective CPU cgroup bound differs")
    require(group.joinpath("memory.swap.current").read_text().strip() == "0", "Own cgroup used swap")
    return identity


# Arithmetic, tensor exports and the fixed numerical/dispatch gates are exactly
# the frozen v1 function. Only its ownership/admission globals are replaced.
save = FunctionType(prior.save.__code__, dict(prior.__dict__, OUT=OUT))
require_tiled_trace, passes_gate = prior.require_tiled_trace, prior.passes_gate
run = FunctionType(prior.run.__code__, dict(prior.__dict__, validate=validate,
    owned_lease=owned_lease, MANIFEST=MANIFEST, OUT=OUT, save=save))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--execute", action="store_true")
    group.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest = load(MANIFEST)
    if args.dry_run:
        validate(manifest)
        print(json.dumps({"dry_run": True, "control_sha256": control_sha(manifest), "gpu_load": False}))
    else:
        try:
            run(manifest)
        except Exception as error:
            save("failure.json", {"status": "failed_tiled_primitive", "error": repr(error),
                "manifest_sha256": sha(MANIFEST), "optimizer_step": False})
            raise
