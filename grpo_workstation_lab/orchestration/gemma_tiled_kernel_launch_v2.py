"""One parent admission and original process identity for the reviewed v2 probe."""

import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import gemma_tiled_kernel_probe_v2 as probe
import lease_run


def publish(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        temporary.chmod(0o400)
        os.link(temporary, path)
    finally:
        temporary.unlink()


def launch():
    manifest = probe.load(probe.MANIFEST)
    probe.validate(manifest, execute=True)
    for name in ("launch.json", "parent_admission.json", "original_runtime_identity.json", "code_snapshot",
                 "parent_source_snapshot", "start.json", "result.json", "failure.json", "unit.log"):
        probe.require(not (probe.OUT / name).exists(), "A prior admission/attempt exists; adjudicate it first")
    available = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:"))) * 1024
    probe.require(available >= 66 * 2**30 and shutil.disk_usage(probe.OUT).free >= 101 * 2**30,
                  "Fresh host/disk reserve unavailable")
    # The pinned launcher repeats live GPU/lease/CPU/port/disk checks under its lock.
    snapshot = probe.OUT / "parent_source_snapshot"
    snapshot.mkdir()
    for name, digest in manifest["code_sha256"].items():
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        data = (probe.ROOT / name).read_bytes()
        target.write_bytes(data)
        target.chmod(0o400)
        probe.require(probe.sha(target) == digest, "Source drift during parent archive")
    manifest_sha = probe.sha(probe.MANIFEST)
    publish(probe.OUT / "parent_admission.json", {"utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest_sha, "control_sha256": manifest["control_sha256"],
        "code_sha256": manifest["code_sha256"], "mem_available_bytes": available})
    lease_run.launch(probe.MANIFEST)
    fields = probe.unit_fields()
    launch_record = probe.load(probe.OUT / "launch.json")
    invocation = re.search(r"invocation ID: ([0-9a-f]{32})", launch_record["stderr"])
    pid, cgroup = int(fields["MainPID"]), fields["ControlGroup"]
    probe.require(fields["ActiveState"] == "active" and invocation is not None
        and fields["InvocationID"] == invocation.group(1), "Original parent launch identity unavailable")
    publish(probe.OUT / "original_runtime_identity.json", {"unit": probe.UNIT,
        "main_pid": pid, "main_start_ticks": probe.process_identity(pid, cgroup),
        "invocation_id": fields["InvocationID"], "cgroup": cgroup,
        "manifest_sha256": manifest_sha, "control_sha256": manifest["control_sha256"],
        "observed_unit": fields, "utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    launch()
