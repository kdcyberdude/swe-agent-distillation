"""New no-update replay candidate selecting nested checkpoint modules."""

import argparse
import json
import os
from pathlib import Path
from types import FunctionType

import natural17_chunked_replay_v1 as prior

ROOT, LAB, CAPTURE, replay, base = prior.ROOT, prior.LAB, prior.CAPTURE, prior.replay, prior.base
RUN_ID = "NATURAL17RECOMPUTEDREPLAY1"
OUT = LAB / "experiments" / RUN_ID
MANIFEST = OUT / "manifest.json"
UNIT = "grpo-lab-natural17recomputedreplay1.service"
LABELS = prior.LABELS
FACTORY = {**prior.FACTORY, "name": "qat_recomputed_qv_norm_policy_v1",
           "nested_checkpoint_modules": ["mlp", "q", "v", "q_norm"]}
EXECUTOR = LAB / "orchestration/natural17_recomputed_replay_exec_v1.py"
LEARNER_COMMAND = [str(ROOT / "benchmarks/.venv/bin/torchrun"), "--nnodes=1",
                   "--nproc-per-node=6", "--max-restarts=0", "--master-addr=127.0.0.1",
                   "--master-port=29674", str(Path(__file__)), "--output-dir", str(OUT)]
COMMAND = [*prior.COMMAND[:-1], str(EXECUTOR)]
REQUEST = {**prior.REQUEST, "artifact_root": str(OUT), "ports": [29674]}
SOURCE_NAMES = prior.SOURCE_NAMES | {
    "grpo_workstation_lab/adapters/natural17_recomputed_replay_v1.py",
    "grpo_workstation_lab/adapters/qat_recomputed_replay_binding_v1.py",
    "grpo_workstation_lab/adapters/qat_recomputed_mlp_policy_v1.py",
    "grpo_workstation_lab/adapters/qat_recomputed_qv_norm_policy_v1.py",
    "grpo_workstation_lab/orchestration/natural17_recomputed_replay_exec_v1.py",
    "grpo_workstation_lab/orchestration/natural17_recomputed_replay_monitor_v1.py",
    "grpo_workstation_lab/tests/test_natural17_recomputed_replay_v1.py",
    "grpo_workstation_lab/tests/test_qat_recomputed_mlp_policy_v1.py",
    "grpo_workstation_lab/tests/test_qat_recomputed_qv_norm_policy_v1.py",
    "grpo_workstation_lab/tests/test_qat_chunked_replay_binding_v1.py",
    "grpo_workstation_lab/tests/test_qat_loss_entry_cpu_integration_v1.py",
    "benchmarks/.venv/lib/python3.12/site-packages/torch/utils/checkpoint.py",
}
control_sha = prior.control_sha


def checked_review(review, marker):
    if marker == "APPROVED_NATURAL17CHUNKEDREPLAY1":
        marker = "APPROVED_NATURAL17RECOMPUTEDREPLAY1"
    prior.checked_review(review, marker)


def clone(function):
    value = FunctionType(function.__code__, globals(), function.__name__,
                         function.__defaults__, function.__closure__)
    value.__kwdefaults__ = function.__kwdefaults__
    return value


# Reuse the original exact numerical, capture, resource and CUDA prerequisite
# gates with this candidate's source set, paths, commands and review marker.
validate_sources = clone(prior.validate_sources)
validate_for_execution = clone(prior.validate_for_execution)
validate_capture = clone(prior.validate_capture)


def run(output_dir):
    manifest = json.loads(MANIFEST.read_text())
    validate_for_execution(manifest)
    case = validate_capture(CAPTURE, manifest)
    base.require(output_dir.resolve() == OUT.resolve(), "Only the new frozen output root is permitted")
    from qat_recomputed_replay_binding_v1 import bind_policy_factory, make_scorer
    import qat_full_update as updater
    import torch

    base.require(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is True,
                 "Original BF16 reduction permission differs; no precision intervention is admitted")
    rank, pid = int(os.environ["LOCAL_RANK"]), os.getpid()
    ticks = int(Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19])
    base.require(rank in range(6) and UNIT in Path(f"/proc/{pid}/cgroup").read_text(),
                 "Worker is outside the exact recomputed replay cgroup")
    identity = {"rank": rank, "gpu_uuid": replay.UUIDS[rank], "worker_pid": pid,
                "worker_start_ticks": ticks, "invocation_id": os.environ.get("INVOCATION_ID"),
                "manifest_sha256": replay.file_sha(MANIFEST)}
    names = ("RUN_MANIFEST", "INPUT", "CAPTURE_DIR", "INPUT_SHA", "ACTION_SHA",
             "validate_code_pins", "validate_capture", "score")
    saved = {name: getattr(replay, name) for name in names}
    previous = (base.OUT, base.MANIFEST, base.validate_sources)
    try:
        replay.score = make_scorer(saved["score"], case, identity, OUT)
        base.OUT, base.MANIFEST, base.validate_sources = OUT, MANIFEST, validate_sources
        with bind_policy_factory(updater.resum):
            base.run(output_dir)
    finally:
        base.OUT, base.MANIFEST, base.validate_sources = previous
        for name, value in saved.items():
            setattr(replay, name, value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        validate_sources(json.loads(MANIFEST.read_text()))
        print(json.dumps({"dry_run": True, "factory": FACTORY, "gpu_load": False, "optimizer_step": False}))
    else:
        run(args.output_dir)
