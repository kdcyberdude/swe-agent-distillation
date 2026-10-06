"""Exact replacement actor namespace; sealed V1 trace sources remain unchanged."""
import argparse
import json
from pathlib import Path
from types import FunctionType

import native_autoregressive_trace_bridge_v1 as bridge
import native_autoregressive_trace_verify_v1 as verify


def configure():
    expected = (
        "RESUMTRACENATIVE5090V2", "grpo-lab-resumtracenative5090v2.service",
        bridge.source.LAB / "experiments/RESUMTRACENATIVE5090V2", "resumtrace-native35-v2")
    current = (bridge.IDENT, bridge.UNIT, bridge.OUT, bridge.REQUEST_ID)
    original = (
        "RESUMTRACENATIVE5090V1", "grpo-lab-resumtracenative5090v1.service",
        bridge.source.LAB / "experiments/RESUMTRACENATIVE5090V1", "resumtrace-native35-v1")
    bridge.source.require(current in (original, expected), "Conflicting trace namespace")
    bridge.IDENT, bridge.UNIT, bridge.OUT, bridge.REQUEST_ID = expected


def caller():
    replacements = {
        "http://127.0.0.1:8033/v1": "http://127.0.0.1:8034/v1",
        "http://127.0.0.1:8033/v1/completions": "http://127.0.0.1:8034/v1/completions"}
    constants = verify.run.__code__.co_consts
    bridge.source.require(sum(value in replacements for value in constants if isinstance(value, str)) == 2,
        "Expected exactly two sealed caller endpoint literals")
    code = verify.run.__code__.replace(co_consts=tuple(
        replacements.get(value, value) if isinstance(value, str) else value for value in constants))
    return FunctionType(code, verify.run.__globals__, "run", verify.run.__defaults__, verify.run.__closure__)


def run(path, output):
    configure()
    return caller()(path, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.manifest, args.output_dir)
    print(json.dumps({"status": result["status"], "request_count": result["request_count"],
        "parity": result["verified"]["strict_current_native_vs_behavior"]}))
