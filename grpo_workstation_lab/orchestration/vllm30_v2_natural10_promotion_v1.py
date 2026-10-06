"""Create-only, hash-bound all-PP resident promotion before NATURAL10 actor."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat


LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "experiments/VLLM30V2NATURAL10"
UNIT = "grpo-lab-vllm30v2natural10.service"
CUTOFF_SECONDS = 300
UUIDS = (
    "GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4",
    "GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67",
    "GPU-1738707b-dfa6-96df-839a-a291d4272011",
)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read(path: Path) -> tuple[dict, str]:
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or
            stat.S_IMODE(info.st_mode) != 0o600 or info.st_size > 131072):
        raise ValueError(f"NATURAL10 promotion input is not private: {path}")
    raw = path.read_bytes()
    if len(raw) != info.st_size:
        raise ValueError("NATURAL10 promotion input changed during read")
    row = json.loads(raw)
    if not isinstance(row, dict):
        raise ValueError("NATURAL10 promotion input is not an object")
    return row, _sha(raw)


def eligible(*, invocation: str, main_pid: int, main_start_ticks: int,
             elapsed_seconds: float, workers: dict[str, list[dict]],
             out: Path = OUT) -> dict:
    """Bind a completed live pre-attestation to current PP GPU workers."""
    if not 0 <= elapsed_seconds <= CUTOFF_SECONDS:
        raise ValueError("NATURAL10 all-PP resident promotion deadline passed")
    if list((out / "resident").glob("guard-failure-*.json")):
        raise ValueError("NATURAL10 resident guard failure exists")
    if len(list((out / "resident").glob("resident-*.json"))) != 3:
        raise ValueError("NATURAL10 does not have exactly three resident receipts")
    pre, pre_sha = _read(out / "pre_request_attestation.json")
    if (pre.get("status") != "live_selected_resident_identity_pass" or
            pre.get("phase") != "pre_request" or pre.get("unit") != UNIT or
            pre.get("invocation_id") != invocation or pre.get("main_pid") != main_pid or
            pre.get("main_start_ticks") != main_start_ticks):
        raise ValueError("NATURAL10 saved live pre-attestation differs")
    rows = pre.get("workers")
    if not isinstance(rows, list) or len(rows) != 3:
        raise ValueError("NATURAL10 PP worker set is incomplete")
    selected = []
    for rank, uuid in enumerate(UUIDS):
        row = rows[rank]
        if (row.get("pp_rank") != rank or row.get("gpu_uuid") != uuid or
                workers.get(uuid) != [{"pid": row.get("pid"), "start_ticks": row.get("start_ticks")}]):
            raise ValueError("NATURAL10 live PP rank/GPU/start differs")
        path = out / "resident" / f"resident-pp{rank}-{row['pid']}.json"
        resident, resident_sha = _read(path)
        if (resident.get("pid") != row["pid"] or resident.get("pp_rank") != rank or
                resident.get("invocation_id") != invocation or
                resident.get("boot_id") != row.get("boot_id") or
                resident_sha != row.get("resident_sha256") or
                resident.get("loaded_lora_adapter_ids") != [] or
                resident.get("policy_version") != "base"):
            raise ValueError("NATURAL10 resident receipt identity differs")
        selected.append({"pp_rank": rank, "gpu_uuid": uuid, "pid": row["pid"],
                         "start_ticks": row["start_ticks"], "resident_sha256": resident_sha})
    return {"schema_version": 1, "event": "all_pp_resident_promoted",
            "experiment_id": "VLLM30V2NATURAL10", "unit": UNIT,
            "invocation_id": invocation, "main_pid": main_pid,
            "main_start_ticks": main_start_ticks,
            "elapsed_seconds": elapsed_seconds,
            "pre_request_attestation_sha256": pre_sha,
            "workers": selected}


def write_promotion(row: dict, out: Path = OUT) -> Path:
    path = out / "resident_promotion.json"
    raw = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return path


def verify_promotion(*, invocation: str, main_pid: int, main_start_ticks: int,
                     workers: dict[str, list[dict]], out: Path = OUT) -> dict:
    saved, _ = _read(out / "resident_promotion.json")
    expected = eligible(invocation=invocation, main_pid=main_pid,
                        main_start_ticks=main_start_ticks,
                        elapsed_seconds=saved.get("elapsed_seconds", -1),
                        workers=workers, out=out)
    if saved != expected:
        raise ValueError("NATURAL10 resident promotion changed after creation")
    return saved
