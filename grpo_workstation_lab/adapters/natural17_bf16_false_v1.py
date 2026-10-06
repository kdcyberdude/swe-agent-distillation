"""No-update full NATURAL17 replay with BF16 reduced-precision reduction disabled."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import natural17_learner_replay_v6 as base
from learner_suffix_discriminator_v2 import atomic_new_json

ROOT, LAB, CAPTURE = base.ROOT, base.LAB, base.CAPTURE
replay = base.replay
BASE_SHA = base.BASE_SHA
OUT = LAB / "experiments/NATURAL17BF16FALSEV1"
MANIFEST = OUT / "manifest.json"
LABELS = ("full", "first", "sliding_active", "midpoint")


def validate_sources(manifest):
    base.require(manifest.get("id") == "NATURAL17BF16FALSEV1" and
        manifest.get("optimizer_step") is False and
        manifest.get("qualified_for_optimizer") is False and
        manifest.get("base_sha256") == BASE_SHA and
        manifest.get("precision_intervention") == {
            "allow_bf16_reduced_precision_reduction": False,
            "required_initial_readback": True,
            "restore_initial_value": True}, "No-update precision contract differs")
    for name, expected in manifest["code_sha256"].items():
        base.require(replay.file_sha(ROOT / name) == expected, f"Source hash mismatch: {name}")
    base.require(replay.file_sha(base.CONTRACT) == manifest["contract_sha256"],
                 "Frozen parity contract changed")


def validate_capture(root=CAPTURE, manifest=None):
    if manifest is None:
        manifest = json.loads(MANIFEST.read_text())
    return base.validate_capture(root, manifest)


def make_scorer(original, torch, rank, case, manifest_sha):
    """Persist each actual score vector with exact input and precision readbacks."""
    full_ids = case["prompt"] + case["generated"]
    inputs = {"full": (full_ids, case["action_positions"])}
    for label in LABELS[1:]:
        count = replay.PREFIX_ACTION_INDICES[label] + 1
        inputs[label] = (full_ids[:replay.PROMPT_COUNT + count],
                         case["action_positions"][:count])
    call = 0

    def score(policy, ids, positions, resum):
        nonlocal call
        base.require(call < len(LABELS), "Unexpected extra scoring forward")
        label = LABELS[call]
        exact_ids, exact_positions = ids.tolist(), positions.tolist()
        base.require((exact_ids, exact_positions) == inputs[label],
                     "Frozen scoring input or call order differs")
        before = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        base.require(before is False, "BF16 reduction permission enabled before score")
        scores = original(policy, ids, positions, resum)
        after = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        base.require(after is False and len(scores) == len(exact_positions) and
                     all(type(value) in (int, float) and math.isfinite(value) for value in scores),
                     "BF16 permission changed or finite score vector missing")
        pid = os.getpid()
        ticks = int(Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19])
        row = {"schema_version": 1, "experiment_id": "NATURAL17BF16FALSEV1",
            "rank": rank, "gpu_uuid": replay.UUIDS[rank], "pid": pid,
            "start_ticks": ticks, "invocation_id": os.environ.get("INVOCATION_ID"),
            "manifest_sha256": manifest_sha, "label": label,
            "input_ids_sha256": replay.digest(json.dumps(exact_ids, separators=(",", ":")).encode()),
            "action_positions": exact_positions, "score_count": len(scores), "scores": scores,
            "score_array_sha256": replay.digest(json.dumps(scores, separators=(",", ":")).encode()),
            "bf16_reduction_before": before, "bf16_reduction_after": after,
            "optimizer_step": False}
        base.require(isinstance(row["invocation_id"], str) and len(row["invocation_id"]) == 32,
                     "Exact precision invocation missing")
        atomic_new_json(OUT / f"precision_rank_{rank}_{label}.json", row)
        call += 1
        return scores

    return score


def run(output_dir):
    manifest = json.loads(MANIFEST.read_text())
    validate_sources(manifest)
    case = validate_capture(CAPTURE, manifest)
    base.require(output_dir.resolve() == OUT.resolve() and
                 os.environ.get("QAT_LAB_GPU_LEASE") == "1" and
                 os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and
                 os.environ.get("CUDA_VISIBLE_DEVICES") == "0,1,2,3,4,5",
                 "Exact exclusive six-GPU output/lease required")
    import torch

    rank = int(os.environ["LOCAL_RANK"])
    base.require(rank in range(6), "Exactly six ranks required")
    initial = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    base.require(initial is True, "Initial BF16 reduction permission differs from baseline")
    original = replay.score
    previous_bindings = (base.OUT, base.MANIFEST, base.validate_sources)
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        base.require(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False,
                     "BF16 reduction permission did not disable")
        replay.score = make_scorer(original, torch, rank, case, replay.file_sha(MANIFEST))
        base.OUT, base.MANIFEST, base.validate_sources = OUT, MANIFEST, validate_sources
        base.run(output_dir)
    finally:
        replay.score = original
        base.OUT, base.MANIFEST, base.validate_sources = previous_bindings
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = initial


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    validate_sources(manifest)
    case = validate_capture(CAPTURE, manifest)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "manifest_sha256": replay.file_sha(MANIFEST),
            "prompt_tokens": len(case["prompt"]), "generated_tokens": len(case["generated"]),
            "bf16_reduction_requested": False, "scoring_calls_per_rank": len(LABELS),
            "optimizer_step": False}))
    else:
        run(args.output_dir)
