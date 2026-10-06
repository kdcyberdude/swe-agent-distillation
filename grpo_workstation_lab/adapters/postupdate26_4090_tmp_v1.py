"""Short, private ZeroMQ TMPDIR for one POSTUPDATEACTOR26_4090V1 service invocation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess


UNIT = "grpo-lab-postupdateactor26_4090v1.service"
TMP = Path(f"/tmp/grpo-postup26b-u{os.getuid()}")
MARKER = ".grpo-postup26b-owner.json"
MAX_SUN_PATH = 107


def check_tmp_path(path: Path = TMP) -> None:
    # vLLM's observed UUID basename had 36 bytes. Leave extra room for its
    # socket names; POSIX sun_path holds at most 107 pathname bytes here.
    if (not path.is_absolute() or path.parent != Path("/tmp") or
            len(os.fsencode(str(path))) + 1 + 64 > MAX_SUN_PATH):
        raise ValueError("POSTUPDATEACTOR26_4090V1 ZeroMQ temporary socket path exceeds safe bound")
    if path.is_symlink() or path.exists():
        raise FileExistsError(f"POSTUPDATEACTOR26_4090V1 temporary path already exists: {path}")


def create_tmp(invocation_id: str, path: Path = TMP) -> Path:
    check_tmp_path(path)
    if not invocation_id:
        raise ValueError("systemd invocation ID required")
    os.mkdir(path, 0o700)
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or
            stat.S_IMODE(info.st_mode) != 0o700):
        raise ValueError("POSTUPDATEACTOR26_4090V1 TMPDIR owner or mode differs")
    record = {"experiment_id": "POSTUPDATEACTOR26_4090V1", "unit": UNIT,
              "uid": os.getuid(), "device": info.st_dev, "inode": info.st_ino,
              "invocation_id": invocation_id}
    raw = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode()
    fd = os.open(path / MARKER, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return path


def unit_active() -> bool:
    response = subprocess.run(["systemctl", "--user", "show", UNIT,
                               "-p", "ActiveState", "-p", "MainPID", "-p", "ControlGroup"],
                              check=True, capture_output=True, text=True, timeout=5)
    properties = dict(line.split("=", 1) for line in response.stdout.splitlines() if "=" in line)
    state = properties.get("ActiveState")
    if state not in ("inactive", "failed") or properties.get("MainPID") != "0":
        return True
    cgroup = properties.get("ControlGroup", "")
    if cgroup:
        cgroup_dir = Path("/sys/fs/cgroup") / cgroup.lstrip("/")
        if cgroup_dir.exists():
            for directory in (cgroup_dir, *[p for p in cgroup_dir.rglob("*") if p.is_dir()]):
                if any((directory / "cgroup.procs").read_text().splitlines()):
                    return True
    return False


def cleanup_tmp(path: Path = TMP, *, active: bool | None = None) -> None:
    if path != TMP or path.parent != Path("/tmp") or path.is_symlink():
        raise ValueError("cleanup path differs from owned POSTUPDATEACTOR26_4090V1 TMPDIR")
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or
            stat.S_IMODE(info.st_mode) != 0o700):
        raise ValueError("owned POSTUPDATEACTOR26_4090V1 TMPDIR identity differs")
    marker = path / MARKER
    marker_info = marker.lstat()
    if (not stat.S_ISREG(marker_info.st_mode) or marker_info.st_uid != os.getuid() or
            stat.S_IMODE(marker_info.st_mode) != 0o600):
        raise ValueError("POSTUPDATEACTOR26_4090V1 TMPDIR marker is not private")
    record = json.loads(marker.read_text())
    if (record.get("experiment_id") != "POSTUPDATEACTOR26_4090V1" or
            record.get("unit") != UNIT or record.get("uid") != os.getuid() or
            record.get("device") != info.st_dev or record.get("inode") != info.st_ino or
            not record.get("invocation_id")):
        raise ValueError("POSTUPDATEACTOR26_4090V1 TMPDIR marker identity differs")
    if (unit_active() if active is None else active):
        raise ValueError("POSTUPDATEACTOR26_4090V1 service is active; refusing TMPDIR cleanup")
    if not shutil.rmtree.avoids_symlink_attacks:
        raise ValueError("safe POSTUPDATEACTOR26_4090V1 TMPDIR removal is unavailable")
    shutil.rmtree(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleanup", action="store_true", required=True)
    args = parser.parse_args()
    if args.cleanup:
        cleanup_tmp()
        print(TMP)


if __name__ == "__main__":
    main()
