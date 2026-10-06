"""Forward-only 1,025-token QAT probe with a higher guarded allocator cap."""

import argparse
import json
from pathlib import Path

import qat_attention_1025_exception_probe as exception


LAB = Path(__file__).resolve().parents[1]
BASE = LAB.parent / "models/gemma-4-31b-it-qat-w4a16-ct"
OUTPUT = LAB / "experiments/Q0A1025CAP0"
CAP_GIB = {"5090": 23.0, "4090": 20.5}
MAX_SECONDS = 900


def validate_args(args):
    if (args.base.resolve() != BASE.resolve() or args.output_dir.resolve() != OUTPUT.resolve()
            or args.phase != "forward" or args.max_seconds != MAX_SECONDS):
        raise ValueError("Only the exact Q0A1025CAP0 forward contract is permitted")
    if args.forward_receipt is not None:
        raise ValueError("Forward-only probe cannot consume a prior forward receipt")


def run(args):
    """Change only the inherited allocator-cap vector for this process."""
    validate_args(args)
    prior = exception.base.CAP_GIB
    if prior != {"5090": 21.0, "4090": 19.0}:
        raise RuntimeError("Inherited allocator caps changed; refuse unreviewed probe")
    exception.base.CAP_GIB = CAP_GIB.copy()
    try:
        result = exception.run(args)
    finally:
        exception.base.CAP_GIB = prior
    if result.get("phase") != "forward" or result.get("optimizer_step") is not False:
        raise RuntimeError("Inherited probe returned outside forward-only contract")
    guard = result.get("allocator_guard", {})
    if guard.get("allocator_cap_gib") != CAP_GIB.get(guard.get("gpu_kind")):
        raise RuntimeError("Observed allocator cap differs from frozen vector")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--phase", choices=("forward",), required=True)
    parser.add_argument("--max-seconds", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.forward_receipt = None
    result = run(args)
    with (OUTPUT / f"rank_{result['rank']}.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
