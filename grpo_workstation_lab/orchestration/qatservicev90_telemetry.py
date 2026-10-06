"""Pin the existing low-overhead sampler to the QATSERVICEV90 lease."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import sample_resource

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "grpo_workstation_lab/experiments/QATSERVICEV90"
SAMPLE_SHA = "c69d7f13119f56cfdbd98ddab874e0edb041c99b33df9ee7a233982a267e2a39"


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if hashlib.sha256(Path(sample_resource.__file__).read_bytes()).hexdigest() != SAMPLE_SHA:
        raise RuntimeError("Shared telemetry implementation changed")
    manifest = json.loads((OUT / "manifest.json").read_text())
    req = manifest.get("resource_request") or {}
    if (manifest.get("id") != "QATSERVICEV90" or req.get("artifact_root") != str(OUT)
            or req.get("timeout_seconds") != 14400 or len(req.get("gpu_uuids") or []) != 3):
        raise RuntimeError("QAT service telemetry lease differs")
    if args.dry_run:
        print(json.dumps({"dry_run": True, "experiment_id": "QATSERVICEV90",
                          "interval_seconds": 10, "sampler_sha256": SAMPLE_SHA}))
        return
    sys.argv = [sys.argv[0], "QATSERVICEV90", "--interval-seconds", "10"]
    sample_resource.main()


if __name__ == "__main__":
    main()
