"""Bounded, no-update six-rank learner prefix-invariance diagnostic."""

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import sys

from live_parity_replay import validate_capture
from qat_policy_parity import sha256
from qat_train import BASE, ROOT, init_qat_fsdp2_policy

LAB = ROOT / "grpo_workstation_lab"
FROZEN = LAB / "experiments/Q0S2/predeclared_cases.json"
CAPTURE = LAB / "experiments/Q0S2/live_capture.json"
FROZEN_SHA256 = "19d3fd1db3a1b1f45e8ba0a024a119f9f7f901a0402bd323e60492aeba8c7bf6"
CAPTURE_SHA256 = "ae4eea059771cd83bd34b8dbedb525e8b3b6b9d9f70675376fe2124c5de47b4b"
PREFIX_LENGTH = 1332
EXTENDED_LENGTH = 2048


def prefix_pair(frozen: dict, capture: dict) -> tuple[list[int], list[int]]:
    """Bind both prompt inputs to the predeclared and captured exact IDs."""
    expected = {
        "real_bash_tool_first_call": ("tool_template", PREFIX_LENGTH),
        "tool_observation_prefix_2048": ("sliding_gt1024", EXTENDED_LENGTH),
    }
    pair = []
    for name, (kind, length) in expected.items():
        original = next((x for x in frozen["cases"] if x.get("name") == name), None)
        observed = next((x for x in capture["cases"] if x.get("name") == name), None)
        if original is None or observed is None or original.get("kind") != kind or observed.get("kind") != kind:
            raise ValueError(f"Missing or changed case: {name}")
        ids = original["prompt_token_ids"]
        if (len(ids) != length or observed["request"].get("prompt") != ids
                or observed["selected"].get("prompt_token_ids") != ids):
            raise ValueError(f"Frozen/live exact prompt IDs differ: {name}")
        pair.append(ids)
    if pair[0] != pair[1][:PREFIX_LENGTH]:
        raise ValueError("First 1332 token IDs are not identical")
    return pair[0], pair[1]


def compare_prefix(short: list[float], extended: list[float]) -> dict:
    """Only shared, causally scored positions 1..1331 count toward invariance."""
    if len(short) != PREFIX_LENGTH - 1 or len(extended) != PREFIX_LENGTH - 1:
        raise ValueError("Expected one selected logprob for every shared position 1..1331")
    if any(not math.isfinite(x) for x in short + extended):
        raise ValueError("Nonfinite selected logprob")
    delta = [b - a for a, b in zip(short, extended)]

    def summary(start: int, stop: int) -> dict:
        values = [abs(delta[position - 1]) for position in range(start, stop + 1)]
        maximum = max(values)
        return {"positions_inclusive": [start, stop], "count": len(values),
                "mean_abs_nats": sum(values) / len(values), "max_abs_nats": maximum,
                "max_position": start + values.index(maximum)}

    return {"all_shared": summary(1, PREFIX_LENGTH - 1),
            "through_position_1023": summary(1, 1023),
            "positions_1024_to_1331": summary(1024, PREFIX_LENGTH - 1),
            "signed_delta_definition": "extended_context_logprob - prefix_only_logprob",
            "max_signed_delta_nats": delta[summary(1, PREFIX_LENGTH - 1)["max_position"] - 1]}


def forward_hidden(policy, ids, sdpa_kernel_choice: str):
    if sdpa_kernel_choice == "math":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        context = sdpa_kernel(backends=[SDPBackend.MATH])
    else:
        context = nullcontext()
    with context:
        return policy(ids.unsqueeze(0)).squeeze(0)


def run(args: argparse.Namespace) -> None:
    if args.sdpa_kernel == "math" and args.attention_backend != "sdpa":
        raise ValueError("Math SDPA kernel requires --attention-backend sdpa")
    if (os.environ.get("QAT_LAB_GPU_LEASE") != "1"
            or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3,4,5"):
        raise RuntimeError("Parent six-GPU PCI-ordered lease required")
    import torch
    import torch.distributed as dist
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import resum_training as resum
    from qat_full_update import verify_rank_device_identity

    rank = int(os.environ["LOCAL_RANK"])
    identity = verify_rank_device_identity(rank)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        if dist.get_world_size() != 6:
            raise ValueError("Exactly six ranks required")
        bundle = [None]
        if rank == 0:
            try:
                if any((args.output_dir / f"rank_{index}.json").exists() for index in range(6)):
                    raise FileExistsError("Prefix result already exists")
                if sha256(FROZEN) != FROZEN_SHA256 or sha256(CAPTURE) != CAPTURE_SHA256:
                    raise ValueError("Frozen case or live capture bytes changed")
                frozen = json.loads(FROZEN.read_text())
                capture, _ = validate_capture(CAPTURE)
                short, extended = prefix_pair(frozen, capture)
                bundle[0] = {"short": short, "extended": extended}
            except Exception as exc:
                bundle[0] = {"error": f"{type(exc).__name__}: {exc}"}
        dist.broadcast_object_list(bundle, src=0)
        if "error" in bundle[0]:
            raise ValueError(bundle[0]["error"])
        policy = resum.make_policy(BASE, rank=32, alpha=64, attention_backend=args.attention_backend)
        if policy.config.final_logit_softcapping != 30:
            raise ValueError("Unexpected final logit softcap")
        policy, _ = init_qat_fsdp2_policy(policy, BASE)
        policy.eval()
        positions = torch.arange(1, PREFIX_LENGTH, dtype=torch.long, device="cuda")
        scored = []
        with torch.no_grad():
            for name in ("short", "extended"):
                ids = torch.tensor(bundle[0][name], dtype=torch.long, device="cuda")
                hidden = forward_hidden(policy, ids, args.sdpa_kernel)
                values = resum.selected_logprobs(hidden, policy.lm_head, ids, positions,
                                                  chunk_size=64, softcap=30)
                scored.append(values.float().cpu().tolist())
                del hidden, ids, values
        report = {"schema_version": 1, "rank_identity": identity,
                  "attention_backend": args.attention_backend, "sdpa_kernel": args.sdpa_kernel,
                  "policy": "base + zero rank-32 LoRA",
                  "source_model": BASE.name, "frozen_cases_sha256": FROZEN_SHA256,
                  "capture_sha256": CAPTURE_SHA256, "sequence_lengths": [PREFIX_LENGTH, EXTENDED_LENGTH],
                  "shared_prefix_tokens": PREFIX_LENGTH, "selected_positions_inclusive": [1, PREFIX_LENGTH - 1],
                  "comparison": compare_prefix(*scored),
                  "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved(rank) / 2**30,
                  "qualified_for_optimizer": False}
        with (args.output_dir / f"rank_{rank}.json").open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--attention-backend", choices=("sdpa", "flex_attention"), default="sdpa")
    parser.add_argument("--sdpa-kernel", choices=("auto", "math"), default="auto")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
