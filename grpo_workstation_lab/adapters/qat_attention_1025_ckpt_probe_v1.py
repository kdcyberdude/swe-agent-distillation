"""Forward-only 1,025-token QAT probe with nonreentrant text checkpointing."""

import argparse
import json
from pathlib import Path

import qat_attention_1025_exception_probe as exception


LAB = Path(__file__).resolve().parents[1]
BASE = LAB.parent / "models/gemma-4-31b-it-qat-w4a16-ct"
OUTPUT = LAB / "experiments/Q0A1025CKPT0"
MAX_SECONDS = 900
ORIGINAL_CAP_GIB = {"5090": 21.0, "4090": 19.0}


def validate_args(args):
    if (args.base.resolve() != BASE.resolve() or args.output_dir.resolve() != OUTPUT.resolve()
            or args.phase != "forward" or args.max_seconds != MAX_SECONDS
            or args.forward_receipt is not None):
        raise ValueError("Only the exact Q0A1025CKPT0 forward contract is permitted")


def run(args):
    validate_args(args)
    if exception.base.CAP_GIB != ORIGINAL_CAP_GIB:
        raise RuntimeError("Inherited allocator caps changed")
    original = exception.base.configure_gradient_checkpointing

    def enable_for_forward(policy, *, disabled):
        if disabled is not True:
            raise RuntimeError("Inherited forward checkpointing call changed")
        return original(policy, disabled=False)

    exception.base.configure_gradient_checkpointing = enable_for_forward
    try:
        result = exception.run(args)
    finally:
        exception.base.configure_gradient_checkpointing = original
    if (result.get("phase") != "forward" or result.get("optimizer_step") is not False
            or result.get("gradient_checkpointing") is not True):
        raise RuntimeError("Inherited result does not attest checkpointed forward")
    guard = result.get("allocator_guard", {})
    if guard.get("allocator_cap_gib") != ORIGINAL_CAP_GIB.get(guard.get("gpu_kind")):
        raise RuntimeError("Observed allocator cap differs from original vector")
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
