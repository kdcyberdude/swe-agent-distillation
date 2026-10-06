"""Source-bound, no-update NATURAL17 chunked replay; admission is separate."""

import argparse
import json
import os
from pathlib import Path

import natural17_learner_replay_v6 as base

ROOT, LAB, CAPTURE, replay = base.ROOT, base.LAB, base.CAPTURE, base.replay
RUN_ID = "NATURAL17CHUNKEDREPLAY1"
OUT = LAB / "experiments" / RUN_ID
MANIFEST = OUT / "manifest.json"
UNIT = "grpo-lab-natural17chunkedreplay1.service"
LABELS = ("full", "first", "sliding_active", "midpoint")
FACTORY = {"name": "qat_chunked_activations_policy_v1", "rank": 32, "alpha": 64,
           "token_chunk": 1024, "attention_backend": "gemma_tiled_efficient_training_v1",
           "bf16_reduction_intervention": False}
EXECUTOR = LAB / "orchestration/natural17_chunked_replay_exec_v1.py"
LEARNER_COMMAND = [str(ROOT / "benchmarks/.venv/bin/torchrun"), "--standalone",
                   "--nproc-per-node=6", "--max-restarts=0", str(Path(__file__)),
                   "--output-dir", str(OUT)]
COMMAND = ["/usr/bin/env", "QAT_LAB_GPU_LEASE=1", "CUDA_DEVICE_ORDER=PCI_BUS_ID",
           "CUDA_VISIBLE_DEVICES=0,1,2,3,4,5", "PYTHONDONTWRITEBYTECODE=1",
           str(ROOT / "benchmarks/.venv/bin/python"), str(EXECUTOR)]
REQUEST = {"artifact_root": str(OUT), "physical_gpu_indices": list(range(6)),
           "gpu_uuids": replay.UUIDS, "per_gpu_peak_vram_gib_estimate_by_index": [23, 23, 21, 21, 21, 23],
           "per_gpu_allocator_cap_gib_by_index": [22, 22, 20, 20, 20, 22],
           "per_gpu_reserve_gib": 2, "cpu_threads": 16,
           "host_ram_peak_gib_estimate": 120, "host_ram_reserve_gib": 40,
           "docker_slots": 0, "ports": [], "disk_free_min_gib": 100,
           "disk_output_quota_gib": 2, "timeout_seconds": 900, "timeout_stop_seconds": 90}
SOURCE_NAMES = {
    "grpo_workstation_lab/adapters/natural17_chunked_replay_v1.py",
    "grpo_workstation_lab/adapters/natural17_learner_replay_v6.py",
    "grpo_workstation_lab/adapters/natural17_bf16_false_v1.py",
    "grpo_workstation_lab/adapters/qat_chunked_replay_binding_v1.py",
    "grpo_workstation_lab/adapters/qat_chunked_replay_binding_v2.py",
    "grpo_workstation_lab/adapters/qat_chunked_activations_policy_v1.py",
    "grpo_workstation_lab/adapters/qat_chunked_qv_policy_v1.py",
    "grpo_workstation_lab/adapters/qat_tiled_policy_v1.py",
    "grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v1.py",
    "grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v1.py",
    "grpo_workstation_lab/adapters/gemma_efficient_kernel_probe_v1.py",
    "grpo_workstation_lab/adapters/learner_suffix_discriminator_v2.py",
    "grpo_workstation_lab/adapters/apv3_outlier_trace_v4.py",
    "grpo_workstation_lab/adapters/replay_v3_first.py",
    "grpo_workstation_lab/adapters/qat_train.py",
    "grpo_workstation_lab/adapters/qat_load_probe.py",
    "grpo_workstation_lab/adapters/qat_full_update.py",
    "benchmarks/resum_training.py",
    "grpo_workstation_lab/orchestration/natural17_chunked_replay_exec_v1.py",
    "grpo_workstation_lab/orchestration/natural17_chunked_replay_monitor_v1.py",
    "grpo_workstation_lab/orchestration/natural17_bf16_false_monitor_v1.py",
    "grpo_workstation_lab/orchestration/sample_resource.py",
    "grpo_workstation_lab/orchestration/lease_run.py",
    "grpo_workstation_lab/tests/test_natural17_chunked_replay_v1.py",
    "grpo_workstation_lab/reports/qat_chunked_replay_binding_v1_cpu_candidate.json",
    "models/gemma-4-31b-it-qat-w4a16-ct/config.json",
    "models/gemma-4-31b-it-qat-w4a16-ct/tokenizer_config.json",
    "models/gemma-4-31b-it-qat-w4a16-ct/chat_template.jinja",
    "benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py",
    "benchmarks/.venv/lib/python3.12/site-packages/transformers/integrations/sdpa_attention.py",
    "benchmarks/.venv/lib/python3.12/site-packages/transformers/masking_utils.py",
}


def control_sha(manifest):
    controls = {key: value for key, value in manifest.items() if key not in
                {"control_sha256", "status", "admission", "independent_review", "kernel_prerequisite"}}
    return replay.digest(json.dumps(controls, sort_keys=True, separators=(",", ":")).encode())


def validate_sources(manifest):
    base.require(manifest.get("id") == RUN_ID and manifest.get("optimizer_step") is False and
                 manifest.get("qualified_for_optimizer") is False and
                 manifest.get("base_sha256") == base.BASE_SHA and manifest.get("factory") == FACTORY and
                 manifest.get("command") == COMMAND and manifest.get("learner_command") == LEARNER_COMMAND and
                 manifest.get("resource_request") == REQUEST and
                 set(manifest.get("code_sha256", {})) == SOURCE_NAMES and
                 manifest.get("source_sha256") == manifest.get("code_sha256") and
                 manifest.get("control_sha256") == control_sha(manifest),
                 "Frozen chunked no-update/source/resource contract differs")
    base.require(replay.file_sha(base.CONTRACT) == manifest["contract_sha256"], "Frozen contract changed")
    for name, expected in manifest["code_sha256"].items():
        base.require(replay.file_sha(ROOT / name) == expected, f"Source hash mismatch: {name}")
    base.validate_capture(CAPTURE, manifest)


def checked_review(review, marker):
    path = Path((review or {}).get("artifact_path", ""))
    base.require((review or {}).get("decision") == "approved" and path.is_file() and
                 path.resolve().is_relative_to(LAB / "reports") and
                 replay.file_sha(path) == review.get("artifact_sha256") and marker in path.read_text(),
                 "Independent exact-byte review absent or changed")


def validate_for_execution(manifest):
    validate_sources(manifest)
    base.require(manifest.get("status") == "approved_for_one_bounded_task" and
                 manifest.get("admission") == "approved_after_independent_review",
                 "Chunked replay is not admitted")
    checked_review(manifest.get("independent_review"), "APPROVED_NATURAL17CHUNKEDREPLAY1")
    review = manifest["independent_review"]
    base.require(review.get("candidate_control_sha256") == manifest["control_sha256"] and
                 manifest["control_sha256"] in Path(review["artifact_path"]).read_text(),
                 "Independent review does not bind these exact candidate controls")
    import gemma_tiled_kernel_probe_v1 as kernel

    prerequisite = manifest.get("kernel_prerequisite") or {}
    result_path = kernel.OUT / "result.json"
    base.require(prerequisite.get("result_path") == str(result_path) and result_path.is_file() and
                 replay.file_sha(result_path) == prerequisite.get("result_sha256"),
                 "Actual tiled CUDA prerequisite missing or changed")
    checked_review(prerequisite.get("independent_terminal_review"), "APPROVED_GEMMATILEDKERNEL1_TERMINAL")
    kernel.validate(json.loads(kernel.MANIFEST.read_text()), execute=True)
    result = json.loads(result_path.read_text())
    base.require(result.get("status") == "passed_tiled_primitive_screen" and
                 result.get("manifest_sha256") == replay.file_sha(kernel.MANIFEST) and
                 result.get("model_loaded") is False and result.get("optimizer_step") is False and
                 len(result.get("cases", [])) == 4, "Tiled CUDA prerequisite result differs")
    for saved, (uuid, case) in zip(result["cases"],
                                 [(uuid, case) for uuid in kernel.GPU_UUIDS for case in kernel.CASES]):
        base.require(saved.get("gpu_uuid") == uuid and saved.get("case") == case and
                     saved.get("numerical_pass") is True and kernel.passes_gate(saved["differences"]),
                     "Tiled CUDA prerequisite numerical case differs")
        kernel.require_tiled_trace(saved["operator_counts"], (case[1] + 1023) // 1024)


def validate_capture(root=CAPTURE, manifest=None):
    return base.validate_capture(root, json.loads(MANIFEST.read_text()) if manifest is None else manifest)


def run(output_dir):
    manifest = json.loads(MANIFEST.read_text())
    validate_for_execution(manifest)
    case = validate_capture(CAPTURE, manifest)
    base.require(output_dir.resolve() == OUT.resolve(), "Only the new frozen output root is permitted")
    from qat_chunked_replay_binding_v2 import bind_policy_factory, make_scorer
    import qat_full_update as updater
    import torch

    base.require(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is True,
                 "Original BF16 reduction permission differs; no precision intervention is admitted")

    rank, pid = int(os.environ["LOCAL_RANK"]), os.getpid()
    ticks = int(Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19])
    base.require(rank in range(6) and UNIT in Path(f"/proc/{pid}/cgroup").read_text(),
                 "Worker is outside the exact chunked replay cgroup")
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
