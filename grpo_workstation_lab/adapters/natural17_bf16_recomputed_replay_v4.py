"""Source-bound BF16 no-update replay for the separate BF16 serial learner."""

import argparse
import json
import os
from pathlib import Path
from types import FunctionType

import natural17_recomputed_replay_v1 as prior
import qat_bf16_recomputed_policy_v2 as bf16
import qat_bf16_recomputed_replay_binding_v3 as binding

ROOT, LAB, CAPTURE, replay, base = prior.ROOT, prior.LAB, prior.CAPTURE, prior.replay, prior.base
RUN_ID = "NATURAL17BF16RECOMPUTEDREPLAY4"
OUT, UNIT = LAB / "experiments" / RUN_ID, "grpo-lab-natural17bf16recomputedreplay4.service"
MANIFEST = OUT / "manifest.json"
LABELS = prior.LABELS
SOURCE_RECORD = LAB / "reports/qat_recomputed_serial_update_v4_cpu_candidate.json"
LEARNER_SOURCES = json.loads(SOURCE_RECORD.read_text())["source_sha256"]
FACTORY = {**prior.FACTORY, "attention_backend": "gemma_tiled_efficient_training_v2", "name": "qat_bf16_recomputed_policy_v2",
           "adapter_dtype": "bfloat16", "base_parameter_dtype": "bfloat16",
           "fsdp_loader": "qat_bf16_recomputed_policy_v2.init_policy",
           "score_arithmetic": "head_dtype_softcap_then_float32_log_softmax"}
EXECUTOR = LAB / "orchestration/natural17_bf16_recomputed_replay_exec_v4.py"
LEARNER_COMMAND = [str(ROOT / "benchmarks/.venv/bin/torchrun"), "--nnodes=1", "--nproc-per-node=6",
    "--max-restarts=0", "--master-addr=127.0.0.1", "--master-port=29686", str(Path(__file__)),
    "--output-dir", str(OUT)]
COMMAND = [*prior.COMMAND[:-1], str(EXECUTOR)]
REQUEST = {**prior.REQUEST, "artifact_root": str(OUT), "ports": [29686]}
import gemma_tiled_kernel_probe_v6 as qualified_kernel
SOURCE_NAMES = prior.SOURCE_NAMES | set(LEARNER_SOURCES) | qualified_kernel.SOURCE_FILES | {
    "grpo_workstation_lab/adapters/natural17_bf16_recomputed_replay_v4.py",
    "grpo_workstation_lab/adapters/qat_bf16_recomputed_replay_binding_v3.py",
    "grpo_workstation_lab/orchestration/natural17_bf16_recomputed_replay_exec_v4.py",
    "grpo_workstation_lab/orchestration/natural17_bf16_recomputed_replay_monitor_v4.py",
    "grpo_workstation_lab/tests/test_natural17_bf16_recomputed_replay_v4.py",
    "grpo_workstation_lab/reports/qat_recomputed_serial_update_v4_cpu_candidate.json",
    "grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v6.py",
    "grpo_workstation_lab/orchestration/gemma_tiled_kernel_launch_v6.py",
    "grpo_workstation_lab/tests/test_gemma_tiled_kernel_probe_v6.py",
    "grpo_workstation_lab/adapters/qat_bf16_softcap_binding_v1.py",
    "grpo_workstation_lab/adapters/qat_bf16_softcap_logprobs_v1.py",
    "grpo_workstation_lab/adapters/qat_recomputed_serial_update_v4.py",
    "grpo_workstation_lab/tests/test_qat_bf16_softcap_binding_v1.py",
}
control_sha = prior.control_sha


def clone(function, **overrides):
    scope = dict(globals(), **overrides)
    value = FunctionType(function.__code__, scope, function.__name__, function.__defaults__, function.__closure__)
    value.__kwdefaults__ = function.__kwdefaults__
    return value


_validate_sources = clone(prior.validate_sources)
validate_capture = clone(prior.validate_capture)


def validate_sources(manifest):
    _validate_sources(manifest)
    base.require(manifest.get("learner_source_sha256") == LEARNER_SOURCES
        and manifest.get("policy_parity_kind") == "qat_bf16_recomputed_policy_parity_v1",
        "Correct BF16 learner source binding differs")


def checked_review(review, marker):
    if marker == "APPROVED_NATURAL17CHUNKEDREPLAY1":
        marker = "APPROVED_NATURAL17BF16RECOMPUTEDREPLAY4"
    prior.prior.checked_review(review, marker)
    if marker == "APPROVED_GEMMATILEDKERNEL6_TERMINAL":
        import gemma_tiled_kernel_probe_v6 as kernel
        text = Path(review["artifact_path"]).read_text()
        base.require(replay.file_sha(kernel.MANIFEST) in text
            and replay.file_sha(kernel.OUT / "result.json") in text,
            "Tiled terminal review does not bind the actual manifest and raw result")


def validate_for_execution(manifest):
    code = prior.validate_for_execution.__code__
    changed = {"gemma_tiled_kernel_probe_v1": "gemma_tiled_kernel_probe_v6",
               "APPROVED_GEMMATILEDKERNEL1_TERMINAL": "APPROVED_GEMMATILEDKERNEL6_TERMINAL"}
    code = code.replace(co_names=tuple(changed.get(n, n) for n in code.co_names),
        co_consts=tuple(changed.get(c, c) if isinstance(c, str) else c for c in code.co_consts))
    FunctionType(code, globals(), argdefs=prior.validate_for_execution.__defaults__)(manifest)
    import gemma_tiled_kernel_probe_v6 as kernel
    result = json.loads((kernel.OUT / "result.json").read_text())
    for index, saved in enumerate(result["cases"]):
        base.require(replay.file_sha(kernel.OUT / f"gpu_{index // 2}_{saved['case'][0]}.pt")
            == saved.get("tensor_sha256"), "Actual tiled CUDA raw tensor changed")


def run(output_dir):
    # Preserve the old worker's numerical/capture/no-grad scope. Import the new
    # factory/scorer and replace the cached initializer used by replay.run.
    code = prior.run.__code__
    code = code.replace(co_names=tuple("qat_bf16_recomputed_replay_binding_v3" if n ==
        "qat_recomputed_replay_binding_v1" else n for n in code.co_names))
    # IMPORT_FROM reads the actual binding function, so scope its extra source
    # argument through a narrow temporary module binding and restore on exit.
    saved_scorer, saved_loader = binding.make_scorer, replay.init_qat_fsdp2_policy
    def selected_scorer(original, case, identity, out):
        return saved_scorer(original, case, identity, out, LEARNER_SOURCES)
    try:
        binding.make_scorer = selected_scorer
        replay.init_qat_fsdp2_policy = bf16.init_policy
        FunctionType(code, globals(), argdefs=prior.run.__defaults__)(output_dir)
    finally:
        binding.make_scorer = saved_scorer
        replay.init_qat_fsdp2_policy = saved_loader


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
