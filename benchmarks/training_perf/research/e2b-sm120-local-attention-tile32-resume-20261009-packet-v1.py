# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Default-off text-only source/retained-metadata packet preparation."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "e2b-sm120-local-attention-tile32-resume-20261009-"


def sha(path):
    data = Path(path).read_bytes()
    if len(data) > 4 * 2**20:
        raise ValueError("Source/metadata-only preparation cannot read over4MiB: " + str(path))
    return hashlib.sha256(data).hexdigest()


def link(path):
    return {"path": str(path), "sha256": sha(path)}


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def prepare():
    began = time.monotonic()
    acquisition_path = HERE / (PREFIX + "source-acquisition-v1.json")
    acquisition = json.loads(acquisition_path.read_text())
    fork_path = HERE / (PREFIX + "source-proof-v1.json")
    fork = json.loads(fork_path.read_text())
    pins = {}
    private = HERE / (PREFIX + "private-v1")
    for name, row in acquisition["sources"].items():
        path = private / name
        if sha(path) != row["sha256"]:
            raise ValueError("Pinned private source differs: " + name)
        pins[str(path)] = row["sha256"]
        ast.parse(path.read_text())
    for row in fork["files"]:
        path = Path(row["candidate_path"])
        if sha(path) != row["candidate_sha256"] or not row["whole_source_inverse_exact"]:
            raise ValueError("Private seam/inverse differs")
        pins[str(path)] = row["candidate_sha256"]
        ast.parse(path.read_text())
    namespace = private / "flash_attn/__init__.py"
    pins[str(namespace)] = sha(namespace)
    support = [ROOT / "benchmarks/gpu_setup/run.py", ROOT / "benchmarks/training_perf/gpu_queue.py"]
    support += [HERE / name for name in (
        "e2b_actor_density_v1.py", "e2b_owner_snapshot_v2.py",
        "e2b_query_tiled_attention_operation_resume_20261008.py",
        "e2b_query_tiled_attention_readout_resume_20261008.py",
        "e2b_gelu_product_backward_readout_resume_20261008.py",
        "sft31_attention_tail_audit_v1.py", "sft31_sdpa_fp64_reference_v1.py")]
    scripts = [HERE / (PREFIX + suffix) for suffix in (
        "candidate-v1.py", "worker-v1.py", "readout-v1.py", "prepare-v1.py", "fork-v1.py", "packet-v1.py")]
    for path in support + scripts:
        ast.parse(path.read_text())
        pins[str(path)] = sha(path)
    spec = importlib.util.spec_from_file_location("_tile32_held_worker_text_proof", HERE / (PREFIX + "worker-v1.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generated = module.source()
    ast.parse(generated)
    # Python syntax only: this function is never invoked during preparation.
    compile(generated, "private-worker-text-syntax", "exec")
    if any(text in generated for text in (".double()", "torch.matmul", "repeat_kv", "torch.randn", "from transformers")):
        raise ValueError("New reference contraction or generated workload survived adaptation")
    if any(name == "torch" or name == "cutlass" or name == "numpy" or name.startswith(("torch.", "cutlass.", "numpy.")) for name in sys.modules):
        raise ValueError("Preparation imported a numerical framework")
    original_job = ROOT / "benchmarks/results/training_perf/gpu_queue/jobs/e2b_query_tiled_attention_operation_resume_20261008_gpu1_v2"
    runtime_path = original_job / "worker/tiled-attention-operation.json"
    runtime = json.loads(runtime_path.read_text())
    if sha(runtime_path) != "6b795074bdcfdfe2d4930d1e9c245971992591027aaca872da42fd381d70e81a" or runtime["completed"] is not True:
        raise ValueError("Original retained input/reference metadata differs")
    retained = []
    for row, contract in zip(runtime["cases"][:2], module.CASES):
        if [row["case"], row["tokens"], row["head_dim"], row["window"]] != contract:
            raise ValueError("Exact original local retained contract differs")
        retained.append({"case": row["case"], "tokens": row["tokens"], "head_dim": row["head_dim"], "window": row["window"],
                         "original_proof": row["proof"], "full_input_and_reference_tensors": {key: value for key, value in row["tensors"].items() if key.startswith(("input.", "reference64."))},
                         "fixture_scope": "Generated BF16 operands and incoming; not an actual model capture",
                         "reference_scope": row["reference_arithmetic"], "tensor_payload_read_during_preparation": False})
    pins[str(acquisition_path)] = sha(acquisition_path)
    pins[str(fork_path)] = sha(fork_path)
    proof_path = HERE / (PREFIX + "packet-source-proof-v1.json")
    proof = {"schema": "e2b_sm120_tile32_packet_text_proof_v1", "status": "HELD_SOURCE_AND_METADATA_PROOF_PASS",
             "upstream_source_files": acquisition["source_files"], "upstream_bytes": acquisition["source_bytes"],
             "private_patch_files": len(fork["files"]), "reversible_patch_seams": fork["source_patch_seams"],
             "source_sha256": pins, "generated_worker_function_sha256": hashlib.sha256(generated.encode()).hexdigest(),
             "worker_reference_contraction_removed": True, "retained_inputs_not_regenerated": True,
             "complete_storage_guard_present": fork["complete_storage_guards_cover"],
             "numerical_policy_unchanged": {key: module.POLICY[key] for key in ("coordinate_BF16_ULP", "coordinate_full_case_RMS_allowance", "each_row_RMSE_over_reference_row_RMS", "exact_zero_row_budget")},
             "CPU_affinity": sorted(__import__("os").sched_getaffinity(0)), "wall_seconds": time.monotonic() - began,
             "peak_RSS_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
             "framework_imports": 0, "GPU_calls": 0, "CuTE_compilations": 0, "tensor_payload_reads": 0,
             "actual_padded_CuTE_resources_qualified": False}
    write(proof_path, proof)
    pins[str(proof_path)] = sha(proof_path)
    packet = {"schema": "e2b_sm120_local_tile32_operation_preparation_v1", "status": "SOURCE_PREPARED_ROOT_ADMISSION_REQUIRED",
              "prepared_at_UTC": datetime.now(timezone.utc).isoformat(), "default_off": True, "dispatch_allowed": False,
              "root_compile_operation_admission": False,
              "hold_reason": "Root must admit an isolated leased GPU1 cheap compile/local-operation decision; no automatic dispatch",
              "worker_sha256": sha(module.WORKER), "kernel_sha256": sha(module.KERNEL), "reader_sha256": sha(HERE / (PREFIX + "readout-v1.py")),
              "physical_GPU": 1, "UUID": module.original.UUID, "cases": module.CASES, "policy": module.POLICY,
              "source_sha256": pins, "source_proof": link(proof_path), "private_tile_source_proof": link(fork_path),
              "upstream_source_acquisition": link(acquisition_path), "original_runtime": link(runtime_path),
              "original_receipt": link(original_job / "receipt.json"), "retained_cases": retained,
              "root_queue_envelope": {"gpus": [1], "cpu_threads": 1, "worker_threads": 1, "max_ram_gib": 8, "timeout_seconds": 120,
                                      "max_gpu_memory_mib": {"1": 4096}, "kind": "diagnostic", "diagnostic_timing": True, "environment": {}},
              "root_operation_command": [str(ROOT / "benchmarks/.venv/bin/python"), str(module.WORKER), "--run", "--plan", "<root-admitted-plan>", "--output", "{output}"],
              "bounded_cost": {"worker_seconds_including_cold_compile_input_and_output_validation": 110, "queue_seconds": 120,
                               "GPU_hours_max": 120 / 3600, "GPU_added_cap_MiB": 4096, "allocator_GiB": 3.5, "host_RAM_GiB": 8,
                               "retained_proofs_and_receipts_budget_MiB": 128, "independent_CPU_reader_threads": 1, "independent_CPU_reader_seconds": 110, "independent_CPU_reader_RAM_GiB": 2},
              "first_decision": "Can this full-storage-guarded private SM120 local candidate compile and complete both retained forward/backward cases, and pass unchanged full Y/gQ/shared-gK/shared-gV gates against reused references?",
              "why_source_proof_is_insufficient": ["Actual CuTE padded storage and layout/warp eligibility are resolved by compiler", "Installed CUTLASS/quack/tvm ABI compatibility remains unknown", "BF16 P/dScore and grouped KV rounding require independent numerical assessment"],
              "eligibility": {"source_syntax_and_inverse": True, "symbolic_forward_main_bytes": 65536, "symbolic_backward_main_aligned_bytes": 70656,
                              "actual_full_allocation_guard_bytes": 101376, "actual_CuTE_storage_evaluated": False, "actual_register_spills_or_occupancy_measured": False,
                              "forward_tile": [64, 32], "forward_32_query_rows_rejected_by_upstream_alignment": True,
                              "backward_tile": [32, 32], "MMA_warp_layout": [2, 2], "stages": 1,
                              "postprocess_complete_union_guarded": True, "preprocess_no_shared_allocation_for_this_path": True,
                              "local_contract_preserved": "8 Q heads /1 original shared KV, D256, causal previous511+self, scale1/dropout0, original supplied mask and incoming, shared KV gradients"},
              "precision_scope": "BF16 represented Q/K/V; FP32 accumulated QK logits/softmax and contractions; upstream P and dScore are cast to BF16 before MMA; BF16 Y/gQ/shared-gK/gV outputs, shared-KV accumulated in FP32 before one BF16 output",
              "arithmetic_change_requires_qualification": ["Online local softmax reduction differs from original full-row FP32 softmax", "Upstream BF16 P/dScore MMA operands differ from native FP32 probability/gradient products", "FP32 grouped shared-KV sum differs from native BF16 per-query-head cast then shared sum"],
              "new_FP64_reference_GEMMs": 0, "strict_policy_relaxed": False, "performance_qualified": False, "actual7to8k_SFT_numerical_qualified": False,
              "pilot_training_quality_qualified": False, "broader_quality_qualified": False, "automatic_promotion": False,
              "useful_MFU_numerator": "Existing useful allowed-pair FLOPs unchanged; only executed masked/padded work and traffic may be removed",
              "gain_or_hardware_limit_claim": "Unknown until actual numerical qualification and matched critical-path performance measurements"}
    output = HERE / (PREFIX + "preparation-v1.json")
    write(output, packet)
    print(json.dumps({"status": packet["status"], "preparation": str(output), "sha256": sha(output), "source_files_pinned": len(pins), "source_bytes_pinned": sum(Path(path).stat().st_size for path in pins)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0}')


if __name__ == "__main__":
    main()
