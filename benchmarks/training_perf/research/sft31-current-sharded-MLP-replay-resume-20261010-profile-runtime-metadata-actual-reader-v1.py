"""Root-authorized compact metadata review; no trace/tensor/source-registry pass."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-sharded-MLP-replay-resume-20261010-"
BODY = "26702408b07b40b6484fac51b5147f0f95d759c469e9d5daf9daafb5b0b5ceca"
CLOSURE_SHA = "ca9b4aa35cbbaafc25e7a3b1eeb73fca5f66b925e25751d559259b455e03c6df"
COST = {"CPU": 46, "math_threads": 1, "RAM_bytes": 512 * 2**20, "wall_seconds": 45,
        "metadata_source_bytes": 32 * 2**20, "tensor_payload_bytes": 0, "report_bytes": 2 * 2**20}
SEAMS = (
    ("'INNER_MLP_REPLAY_UPDATE1_COMPLETED_ALL_QUALIFICATION_HELD'",
     "'INNER_MLP_REPLAY_UPDATE1_PROFILE_RANK2_COMPLETED_ALL_QUALIFICATION_HELD'"),
    ("and summary['inner_MLP_checkpoint_bypassed'] and summary['order'] == ['candidate']",
     "and summary['inner_MLP_checkpoint_bypassed'] and summary['rank2_complete_update_profile'] and summary['diagnostic_timing'] and summary['order'] == ['candidate']"),
    ("result['profiled_repetition'] is None", "result['profiled_repetition'] == 1"),
    ("result['diagnostic_timing'] is False", "result['diagnostic_timing'] is True"),
    ("not row['profiled']", "row['profiled'] is (rank == 2 and i == 1)"),
    ("HERE/('sft31-current-sharded-MLP-replay-resume-20261010-entry-v1.py')",
     "HERE/('sft31-current-sharded-MLP-replay-resume-20261010-profile-worker-v1.py')"),
)


class BlockFramework(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "triton", "numpy", "transformers", "safetensors", "vllm", "cupy"}:
            raise RuntimeError("Independent metadata review only")


def run():
    require = lambda value, message: None if value else (_ for _ in ()).throw(ValueError(message))
    require(os.sched_getaffinity(0) == {46} and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and all(os.environ.get(key) == "1" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
            "CPU46/math1/no CUDA")
    resource.setrlimit(resource.RLIMIT_AS, (COST["RAM_bytes"], COST["RAM_bytes"]))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("45s metadata review")))
    signal.alarm(45)
    blocker = BlockFramework(); sys.meta_path.insert(0, blocker)
    began = time.monotonic()
    try:
        path = HERE / (PREFIX + "runtime-reader-v1.py")
        spec = importlib.util.spec_from_file_location("retained_current_MLP_metadata_predicates", path)
        held = importlib.util.module_from_spec(spec); spec.loader.exec_module(held)
        held.base.COST = COST
        meta = held.Metadata()
        closure_path = HERE / (PREFIX + "profile-postrun-source-closure-v1.json")
        closure = meta.read(closure_path)
        require(meta.pins[str(closure_path)]["sha256"] == CLOSURE_SHA, "Exact root closed current/archive source evidence")
        plan, manifest = meta.pinned(closure["AP"]), meta.pinned(closure["MF"])
        require(closure["passed"] and closure["current_and_archived_sources_closed"]
                and closure["executed_training_source_sha256"] == BODY and closure["source_count"] == 411
                and closure["source_registry_sha256"] == hashlib.sha256(json.dumps(manifest["source_sha256"], sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                "Closed 411 source registry digest; no repeated source/archive hashes")
        admission_path = HERE / (PREFIX + "profile-actual-root-admission-v1.json")
        admission = meta.read(admission_path)
        review = {"GPU_AP": closure["AP"], "GPU_MF": closure["MF"], "GPU_source_admission": meta.pins[str(admission_path)],
                  "GPU_source_admission_status": admission["status"], "GPU_source_hashes_passed": True,
                  "source_hash_scope": "reused_root_actual_pre_dispatch_source_hash_evidence",
                  "lease_provider": {"path": str(held.base.PROVIDER), "sha256": "3abb16c149a6959de6c1d02ffb2cc0bbbb4442a527798b4a6ed0a07756cba181"}}
        source = held.effective_close_source()
        changed = source
        for before, after in SEAMS:
            require(changed.count(before) == 1 and after not in changed, "Unique actual profile metadata seam")
            changed = changed.replace(before, after, 1)
        inverse = changed
        for before, after in reversed(SEAMS): inverse = inverse.replace(after, before, 1)
        require(inverse == source, "Exact six-seam metadata-only profile inverse")
        scope = {**held.namespace, "PREP": HERE / (PREFIX + "profile-preparation-v1.json"), "COST": COST}
        exec(compile(changed, __file__ + ":retained_metadata_actual_profile", "exec"), scope)
        result = scope["close"](review, meta)
        require(result["runtime_metadata_closure_passed"], "Actual completed profile runtime closure")
        require(plan["job_label"] == "sft31_current_sharded_inner_MLP_complete_update1_profile_rank2_resume_20261010_v1",
                "Exact completed profile job")
        job = held.ROOT / "benchmarks/results/training_perf/gpu_queue/jobs" / plan["job_label"]
        witnesses = closure["actual_all6_executed_source_witnesses"]
        require(len(witnesses) == 12 and len({ref["path"] for ref in witnesses}) == 12, "All12 closed rank source/MLP witnesses")
        by_path = {ref["path"]: ref for ref in witnesses}
        for rank, row in enumerate(result["per_rank"]):
            packed = job / "worker/candidate" / f"packed-retention-rank{rank}.json"
            mlp = job / "worker/candidate" / f"inner-MLP-checkpoint-bypass-rank{rank}.json"
            meta.pinned(by_path[str(packed)])
            row["inner_MLP_checkpoint_bypass"] = held.validate_MLP_receipt(meta.pinned(by_path[str(mlp)]), rank)
        companion_path = job / "worker/candidate/rank2.critical-modules.json"
        companion = meta.read(companion_path)
        boot = meta.read(job / "worker/candidate/rank2.boot.json")
        boot_id_path = Path("/proc/sys/kernel/random/boot_id")
        boot_id_bytes = boot_id_path.read_bytes()
        require(companion["schema"] == "sft31_complete_update_scalar_sources_v1"
                and companion["rank"] == 2 and companion["pid"] == boot["pid"]
                and companion["boot_id"] == boot_id_bytes.decode().strip() and companion["profile_update"] == 1
                and companion["executed_source_fork_sha256"] == BODY and companion["original_methods_restored"] is True
                and companion["tensor_values_captured"] == companion["tensor_references_retained"] == companion["new_CUDA_synchronization_calls"] == 0
                and all(companion[key] is False for key in ("record_shapes", "with_stack", "profile_memory", "FunctionEvent_decoding", "key_averages_table", "prefetch_policy_modified")),
                "Actual rank2 source/PID/boot restoration and capture scope")
        require(companion_path.stat().st_size <= 8 * 2**20 and 0 < len(companion["module_calls"]) <= 16384
                and all(call["rank"] == 2 and call["repetition"] == 1 and call["ordinal"] == index
                        for index, call in enumerate(companion["module_calls"])), "Bounded rank2-only scalar call records")
        trace = job / "worker/candidate/rank2.trace.json"
        require(trace.stat().st_size == companion["trace_bytes"] <= 256 * 2**20, "Actual trace presence/size, stat only")
        require(all(not (job / "worker/candidate" / f"rank{rank}.trace.json").exists()
                    and not (job / "worker/candidate" / f"rank{rank}.critical-modules.json").exists()
                    for rank in (0, 1, 3, 4, 5)), "Rank2-only exported trace and companion")
        anchors = companion["clock_anchors"]
        for anchor in anchors.values(): require(anchor["monotonic_before_ns"] <= anchor["monotonic_after_ns"], "CPU clock brackets")
        require(anchors["before_profile"]["monotonic_after_ns"] < anchors["after_profile"]["monotonic_before_ns"], "Ordered shared-host anchors")
        outer = meta.read(job / "receipt.json")
        result.update(status="CLOSED_ACTUAL_RANK2_COMPLETE_MLP_PROFILE_METADATA_PASS_ALL_QUALIFICATION_HELD",
                      profile_capture={"rank": 2, "pid": companion["pid"], "boot_id": companion["boot_id"],
                      "trace_bytes_stat_only": companion["trace_bytes"], "trace_payload_bytes_read": 0,
                      "companion": meta.pins[str(companion_path)], "module_call_records": len(companion["module_calls"]),
                      "module_properties": len(companion["module_properties"]), "clock_anchors": anchors,
                      "clock_alignment_or_trace_interval_coverage_qualified": False,
                      "owned_profile_hooks_restored_evidence": "Pinned export guard requires both registries restored; actual C0 plus companion original_methods_restored. No separate new-private registry values capture.",
                      "tensor_values_or_references_captured": 0, "new_explicit_CUDA_sync_calls": 0},
                      postrun_source_archive_closure=meta.pins[str(closure_path)],
                      outer_queue_scope={"seconds": outer["wall_seconds"], "board_energy": None, "started_utc": outer.get("started_utc"), "finished_utc": outer.get("finished_utc")},
                      new_saved_state_finite_check=None,
                      previous_uninstrumented_finite_scope="Prerequisite only; no fresh state values read or inherited new-result qualification",
                      measurement_comparability={"throughput_comparable": False, "baseline_gain_pct": None, "time_to_equivalent_quality": None, "DRAM_bandwidth": None, "PCIe_bandwidth": None},
                      qualification=held.QUALIFICATION,
                      schema="large_SFT_rank2_complete_MLP_profile_independent_actual_metadata_review_v1",
                      passed=True, closed_UTC=datetime.now(timezone.utc).isoformat(),
                      actual_metadata=meta.pins, logical_metadata_source_bytes=meta.bytes,
                      unstructured_boot_id_metadata_bytes=len(boot_id_bytes),
                      root_reported_queue_release_UTC="2026-10-10T04:09:24Z",
                      fresh_GPU_owner_or_availability_check_performed=False,
                      framework_imports=0, GPU_calls=0, tensor_payload_bytes_read=0, raw_trace_bytes_read=0,
                      CPU_seconds=time.monotonic() - began)
        require(not any(name in sys.modules for name in ("torch", "triton", "numpy", "transformers", "safetensors", "vllm")), "Zero numerical imports")
        return result
    finally:
        sys.meta_path.remove(blocker)
        signal.alarm(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); result = run()
    encoded = json.dumps(result, indent=2) + "\n"
    if len(encoded.encode()) > COST["report_bytes"]: raise ValueError("Bounded metadata result")
    with args.output.open("x") as stream: stream.write(encoded)
    print(json.dumps({key: result[key] for key in ("status", "passed", "CPU_seconds", "logical_metadata_source_bytes")}))
