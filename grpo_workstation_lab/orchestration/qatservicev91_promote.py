"""Bounded read-only promotion monitor; it never stops the owned QAT service."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
from qatservicev91_attest import (OUT, OUTPUT, UNIT, CGROUP, attest_snapshot, create_only,
                                 sha, source_gate, witness, _stable)
from sample_resource import sample

PROMOTION = OUT / "promotion.json"
FAILURE = OUT / "promotion_failure.json"
UUIDS = set(witness.UUIDS)
NO_LISTENER = "expected exactly one 127.0.0.1:8023 LISTEN socket"


def listener_count() -> int:
    """Count the exact socket tuple used by the pinned live witness."""
    return sum(1 for line in Path("/proc/net/tcp").read_text().splitlines()[1:]
               if len(parts := line.split()) >= 4 and parts[1] == "0100007F:1F57"
               and parts[3] == "0A")


def pending_compilation(error: Exception) -> bool:
    return (isinstance(error, ValueError) and str(error) == NO_LISTENER
            and listener_count() <= 1)


def ready_files() -> bool:
    return (OUT / "server_config.json").is_file() and len(
        list((OUT / "resident").glob("resident-pp*-*.json"))) == 3


def one_attempt(pins: dict) -> dict:
    if not ready_files():
        raise RuntimeError("QAT server config or three resident receipts not ready")
    witness.UNIT = UNIT
    witness.CGROUP = CGROUP
    first = witness.live_snapshot()
    result = attest_snapshot(first, pins)
    if _stable(first) != _stable(witness.live_snapshot()):
        raise RuntimeError("QAT service changed during pre-request attestation")
    metrics = sample(UUIDS, UNIT)
    if (metrics["unit_state"].get("ActiveState") != "active"
            or metrics["unit_state"].get("MemorySwapCurrent") not in {"0", "0B"}
            or metrics["disk_free_bytes"] < 104 * 1024**3):
        raise RuntimeError("QAT service resource safety gate failed")
    if OUTPUT.exists():
        raise RuntimeError("QAT pre-request attestation already exists")
    attestation_raw = (json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n").encode()
    promotion = {"schema_version": 1, "status": "promoted",
                 "unit": UNIT, "invocation_id": result["invocation_id"],
                 "main_pid": result["main_pid"], "worker_count": len(result["workers"]),
                 "attestation_sha256": hashlib.sha256(attestation_raw).hexdigest(),
                 "sample": metrics}
    create_only(PROMOTION, promotion)
    create_only(OUTPUT, result)
    if sha(OUTPUT) != promotion["attestation_sha256"]:
        raise RuntimeError("QAT attestation creation changed bytes")
    return promotion


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    pins = source_gate()
    if args.dry_run:
        print(json.dumps({"dry_run": True, "unit": UNIT, "promotion": str(PROMOTION),
                          "cutoff_seconds": 300, "manifest_sha256": pins["manifest_sha256"]}))
        return
    if OUTPUT.exists() or PROMOTION.exists() or FAILURE.exists():
        raise FileExistsError("QAT promotion already attempted")
    start = time.monotonic()
    errors: list[str] = []
    while time.monotonic() - start < 300:
        try:
            result = one_attempt(pins)
            print(json.dumps({"status": result["status"], "promotion": str(PROMOTION)}))
            return
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
            errors.append(reason)
            if (not pending_compilation(exc) and ready_files()
                    and len(errors) >= 3 and len(set(errors[-3:])) == 1):
                break
            time.sleep(3)
    create_only(FAILURE, {"status": "failed", "unit": UNIT,
                          "elapsed_seconds": time.monotonic() - start,
                          "attempts": len(errors), "last_errors": errors[-3:]})
    raise RuntimeError(f"QAT service promotion failed: {errors[-1] if errors else 'timeout'}")


if __name__ == "__main__":
    main()
