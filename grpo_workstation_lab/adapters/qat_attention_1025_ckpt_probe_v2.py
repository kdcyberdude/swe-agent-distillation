"""Forward-only 1,025-token QAT probe with nonreentrant text checkpointing."""

import argparse
import json
import os
from pathlib import Path

import qat_attention_1025_exception_probe as exception


LAB = Path(__file__).resolve().parents[1]
BASE = LAB.parent / "models/gemma-4-31b-it-qat-w4a16-ct"
OUTPUT = LAB / "experiments/Q0A1025CKPT1"
MAX_SECONDS = 900
ORIGINAL_CAP_GIB = {"5090": 21.0, "4090": 19.0}


def validate_args(args):
    if (args.base.resolve() != BASE.resolve() or args.output_dir.resolve() != OUTPUT.resolve()
            or args.phase != "forward" or args.max_seconds != MAX_SECONDS
            or args.forward_receipt is not None):
        raise ValueError("Only the exact Q0A1025CKPT1 forward contract is permitted")


def run(args):
    validate_args(args)
    if exception.base.CAP_GIB != ORIGINAL_CAP_GIB:
        raise RuntimeError("Inherited allocator caps changed")
    original = exception.base.configure_gradient_checkpointing
    observed = []

    def enable_for_forward(policy, *, disabled):
        if disabled is not True:
            raise RuntimeError("Inherited forward checkpointing call changed")
        enabled = original(policy, disabled=False)
        state = getattr(policy.text_model, "is_gradient_checkpointing", None)
        if enabled is not True or state is not True or observed:
            raise RuntimeError("Nonreentrant checkpointing was not observed before forward")
        rank = int(os.environ["LOCAL_RANK"])
        with (OUTPUT / f"checkpoint_state_rank_{rank}.json").open("x") as stream:
            json.dump({"rank": rank, "is_gradient_checkpointing": state,
                       "use_reentrant": False, "allocator_caps_gib": ORIGINAL_CAP_GIB}, stream)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        observed.append(state)
        return enabled

    exception.base.configure_gradient_checkpointing = enable_for_forward
    try:
        result = exception.run(args)
    finally:
        exception.base.configure_gradient_checkpointing = original
    if (result.get("phase") != "forward" or result.get("optimizer_step") is not False
            or result.get("gradient_checkpointing") is not True or observed != [True]):
        raise RuntimeError("Inherited result does not attest checkpointed forward")
    guard = result.get("allocator_guard", {})
    if guard.get("allocator_cap_gib") != ORIGINAL_CAP_GIB.get(guard.get("gpu_kind")):
        raise RuntimeError("Observed allocator cap differs from original vector")
    return {**result, "observed_is_gradient_checkpointing": observed[0]}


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
