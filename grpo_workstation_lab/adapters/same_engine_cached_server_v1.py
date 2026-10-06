"""Versioned cached one-call bridge with synchronized idle heartbeats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import same_engine_cached_server as cached

LAB = cached.LAB
MANIFEST = LAB / "experiments/SAMEENGCACHESERVE1/manifest.json"
SOURCE_NAMES = cached.SOURCE_NAMES | {
    "grpo_workstation_lab/adapters/same_engine_cached_server_v1.py",
}


def validate_code_pins() -> dict:
    row = json.loads(MANIFEST.read_text())
    pins = row.get("code_sha256") or {}
    cached.bridge.require(row.get("id") == "SAMEENGCACHESERVE1" and
                          row.get("frozen_first_input_sha256") == cached.bridge.INPUT_SHA and
                          row.get("base_sha256") == cached.bridge.BASE_SHA and
                          row.get("neutral_sampling") == cached.bridge.NEUTRAL_SAMPLING and
                          row.get("maximum_generated_tokens") == cached.MAX_OUTPUT and
                          row.get("max_model_len") == 65536 and
                          row.get("input_token_ceiling") == 32768 and
                          row.get("output_token_ceiling") == 32768 and
                          row.get("policy_condition") == "zero_adapter" and
                          row.get("qualified_for_optimizer") is False and
                          row.get("long_context_qualified") is False and
                          row.get("idle_heartbeat_seconds") == 1 and
                          set(pins) == SOURCE_NAMES,
                          "v1 cached bridge manifest differs")
    for name, expected in pins.items():
        cached.bridge.require(cached.bridge.file_sha(cached.bridge.ROOT / name) == expected,
                              f"v1 cached bridge source changed: {name}")
    return row


def run(args: argparse.Namespace) -> None:
    cached.MANIFEST = MANIFEST
    cached.validate_code_pins = validate_code_pins
    cached.run(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8023)
    run(parser.parse_args())
