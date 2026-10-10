"""Held metadata-only closure of the original layer-sharded warmup/Adam1 job."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-sharded-MLP-replay-resume-20261010-"
PREP = HERE / (PREFIX + "preparation-v1.json")
RETAINED = HERE / "sft31-current-GPU-accum-full-update1-resume-20261010-runtime-reader-v1.py"
RETAINED_SHA = "479f10fe6a5033a5cce65c5433ad3023fed06f41d2d280e4d960a76664d20d11"
EARNED_F = {"path": str(HERE / "sft31-current-GPU-accum-full-update1-resume-20261010-closed-readout-v1.json"),
            "bytes": 47605, "sha256": "a9bb3859ba80e015f7fc541ca298d9f8e8d5e8cde120fcf8eaca8573253f7737"}
EARNED_F_RESULT = {"path": str(HERE.parents[1] / "results/training_perf/gpu_queue/jobs/sft31_current_GPU_accum_full_update1_resume_20261010_v1/worker/candidate/result.json"),
                   "bytes": 155638, "sha256": "82ce8651e04a3a743054a8f41703fee4cdf1faa8cf28017a1ca48e530c9341a8"}
COST = {"CPU": 46, "math_threads": 1, "RAM_bytes": 512 * 2**20, "wall_seconds": 90,
        "metadata_source_bytes": 32 * 2**20, "tensor_payload_bytes": 0, "report_bytes": 2 * 2**20}
LOCAL, LAYER, CAP = 2745630720, 300367872, 3045998592


def require(value, message):
    if not value:
        raise ValueError(message)


def retained_module():
    require(hashlib.sha256(RETAINED.read_bytes()).hexdigest() == RETAINED_SHA, "Exact metadata-only reader reuse")
    spec = importlib.util.spec_from_file_location("retained_actual_update1_metadata_reader", RETAINED)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.COST, module.PREP = COST, PREP
    return module


base = retained_module()
ROOT, Metadata, QUALIFICATION = base.ROOT, base.Metadata, base.QUALIFICATION


def validate_layer_stats(raw):
    require(raw["completed"] and raw["actual_training_updates"] == 1
            and raw["mode"] == "candidate" and raw["phase"] == "training"
            and not raw["primary_failure_retained"]
            and raw["no_numerical_training_quality_or_performance_promotion"], "Actual completed binding receipt")
    stats, protocol = raw["stats"], raw["stats"]["layer_protocol"]
    require(protocol["completed"] and protocol["phases"] == [[0, "forward"], [0, "backward"], [1, "forward"], [1, "backward"]]
            and protocol["layer_forward_recompute_calls"] == stats["owner_layer_visits"] == 240
            and protocol["private_VJP_calls"] == 1400
            and protocol["prepared_alias_subclass_guard_bound_at_install"]
            and protocol["methods_and_private_class_restored"] and not protocol["cleanup_errors"]
            and protocol["module_full_backward_hooks"] == 0 and protocol["performance_ready"] is False,
            "Original four phases/240 visits/1400 private VJPs and guarded native alias restoration")
    gathers = stats["raw_gathers_started"]
    require(type(gathers) is int and 0 < gathers <= 237 and stats["raw_gathers_returned"] == gathers,
            "Bounded completed raw gather count")
    require(protocol["new_device_synchronizations_started"] == protocol["new_device_synchronizations_returned"] == 2 * gathers
            and protocol["FSDP_Work_waits_started"] == protocol["FSDP_Work_waits_returned"] >= 0
            and stats["cleanup_device_sync_started"] == stats["cleanup_device_sync_returned"] == 1
            and 0 <= stats["owner_eviction_stream_sync_calls"] <= 236
            and stats["owner_close_stream_sync_calls"] == 1
            and not stats["sharded_cleanup_errors"]
            and stats["raw_group_cleanup"] in ("explicit_owned_group_on_partial_route", "unchanged_original_endpoint_destroyed_all_groups"),
            "Matched Work/device joins, bounded inherited stream waits and owned PG cleanup")
    require(stats["local_shard_bytes"] == LOCAL and stats["maximum_layer_buffer_bytes"] == LAYER
            and stats["original_global_raw_bytes"] == 16473784320
            and LOCAL < stats["final_raw_bytes_before_close"] <= stats["raw_peak_bytes"] <= CAP
            and stats["raw_cap_bytes"] == CAP and stats["owned_raw_released"] and stats["methods_restored"],
            "Persistent shards plus one bounded raw layer and cleanup")
    return {"layer_visits": 240, "private_VJP_calls": 1400, "raw_gathers": gathers,
            "added_device_syncs": protocol["new_device_synchronizations_returned"],
            "pending_FSDP_Work_waits": protocol["FSDP_Work_waits_returned"],
            "owner_eviction_stream_syncs": stats["owner_eviction_stream_sync_calls"],
            "owner_close_stream_syncs": stats["owner_close_stream_sync_calls"],
            "raw_peak_bytes": stats["raw_peak_bytes"], "native_prepared_bound_alias_verified": True,
            "full61_FSDP_state_join_scope": "Completed drain guard from pinned source; no new state-list payload capture",
            "hidden_native_stream_chronology": None, "device_join_source_count_closed": True}


MLP_MODULE_SHA = "02b08e154295bd2d93be83394f0f25c864d63e80621833d2e2d968c493193b6b"
MLP_FORWARD_SHA = "a7e6f4181d9c93cbf53c764df3b2edbde0b5627cf305d56db9fc304d3d3a79d9"


def validate_MLP_receipt(receipt, rank):
    require(receipt["rank"] == rank and receipt["mode"] == "candidate"
            and receipt["completed"] is True and receipt["primary_failure_retained"] is False
            and receipt["all_qualification_held"] is True, "Completed original MLP installation receipt")
    stats = receipt["stats"]
    require(stats["installed_MLPs"] == 60 and stats["MLP_instance_forwards_restored"] is True
            and stats["outer_checkpoints_preserved"] is True and stats["original_MLP_arithmetic_preserved"] is True
            and stats["installed_before_original_warmup"] is True
            and stats["candidate_module_source_sha256"] == MLP_MODULE_SHA
            and stats["candidate_forward_source_sha256"] == MLP_FORWARD_SHA
            and stats["expected_private_VJP_calls_per_backward"] == 700
            and stats["expected_total_private_VJP_calls"] == 1400 and stats["expected_outer_layer_entries"] == 240,
            "All60 actual instance restores, original arithmetic/outer checks and source/count witnesses")
    require(stats["forward_replay_calls_removed"] is None, "No invented actual replay count")
    return {"installed_MLPs": 60, "MLP_instance_forwards_restored": True,
            "outer_checkpoints_preserved": True, "original_MLP_arithmetic_preserved": True,
            "candidate_module_source_sha256": MLP_MODULE_SHA, "candidate_forward_source_sha256": MLP_FORWARD_SHA,
            "actual_removed_forward_replay_calls": None, "qualification_held": True}


def earned_F(meta):
    closure = meta.pinned(EARNED_F)
    require(closure["runtime_metadata_closure_passed"] and closure["framework_imports"] == closure["tensor_payload_bytes_read"] == 0,
            "Earned F metadata runtime closure only")
    require(closure["actual_metadata"][EARNED_F_RESULT["path"]] == EARNED_F_RESULT, "Actual F result pin")
    return closure, meta.pinned(EARNED_F_RESULT)


def source_archive_join(review, meta, plan, manifest):
    closure = meta.pinned(review["postrun_source_archive_closure"])
    digest = hashlib.sha256(json.dumps(manifest["source_sha256"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    require(closure["schema"] == "root_actual_training_source_archive_closure_v1"
            and closure["passed"] and closure["current_and_archived_sources_closed"]
            and closure["job_label"] == plan["job_label"] and closure["AP"] == review["GPU_AP"]
            and closure["MF"] == review["GPU_MF"] and closure["source_count"] == len(manifest["source_sha256"])
            and closure["source_registry_sha256"] == digest
            and closure["executed_training_source_sha256"] == plan["source_check"]["executed_training_source_sha256"]
            and closure["qualification"] and all(value is False for value in closure["qualification"].values()),
            "Pinned actual postrun current/archive source closure; no duplicate hash pass")
    meta.pinned(closure["actual_receipt"])
    return closure


# Every replacement is inverted against the retained metadata-only close.
# No retained tensor scanner, admission or framework function is imported.
SEAMS = (
    ("source_admission['status'] == 'ACTUAL_ENTRY_QUEUE_NAMESPACE_AND_EXPANDED_COMMAND_PASS_RUNTIME_HELD'",
     "source_admission['status'] == review['GPU_source_admission_status']"),
    ("if k not in ('default_off','dispatch_allowed','source_sha256','hold_reason')",
     "if k not in ('default_off','dispatch_allowed','source_sha256','hold_reason','layer_sharded_binding','inner_mlp_replay')"),
    ("meta.read(job/'job.json') == manifest", "meta.read(job/'job.json', review['GPU_MF']) == manifest"),
    ("manifest['cpu_threads'] == 12 and manifest['worker_threads'] == 2", "manifest['cpu_threads'] == 24 and manifest['worker_threads'] == 4"),
    ("'GPU_ACCUM_UPDATE1_COMPLETED_PENDING_CPU_GRADIENT_STATE_DIAGNOSTICS'", "'INNER_MLP_REPLAY_UPDATE1_COMPLETED_ALL_QUALIFICATION_HELD'"),
    ("and summary['original_final_CPU_casts_preserved'] and summary['order'] == ['candidate']",
     "and summary['original_final_CPU_casts_preserved'] is False and summary['GPU_activation_storage'] and summary['layer_sharded_raw_storage'] and summary['inner_MLP_checkpoint_bypassed'] and summary['order'] == ['candidate']"),
    ("    ref = plan['GPU_accum_full_update1']['prerequisites']['actual_update1_closure']\n    old = meta.pinned(ref)\n    old_result = meta.pinned(old['result'])\n    old_active = Path(old['result']['path']).parent",
     "    old, old_result = earned_F(meta)\n    old_active = Path(EARNED_F_RESULT['path']).parent"),
    ("meta.pinned(plan['source_check'])", "meta.pinned(plan['source_check']['proof'])"),
    ("proof['passed'] and old['closure_passed'] and all(old['gates'].values())", "proof['passed'] and old['runtime_metadata_closure_passed']"),
    ("'attention','activation_storage','checkpoint_cache'", "'attention','checkpoint_cache'"),
    ("proof['training_source_sha256']", "proof['rendered_training_source_sha256']"),
    ("runtime['Torch_threads'] == 2", "runtime['Torch_threads'] == 4"),
    ("HERE/(PREFIX+'entry-v1.py')", "HERE/('sft31-current-sharded-MLP-replay-resume-20261010-entry-v1.py')"),
    ("old['per_rank'][rank]['commoninitial220_sha256']", "old_result['per_rank'][rank]['initial_adapter_sha256']"),
    ("and strict['source_inverse']['complete_accumulators_staged_to_CPU_before_original_final_casts']",
     "and strict['source_inverse']['complete_accumulators_staged_to_CPU_before_original_final_casts'] is False"),
    ("plan['GPU_accum_full_update1']['candidate']['path']", "plan['GPU_return_update1']['candidate']['path']"),
    ("rawstats['native_removed'] == rawstats['raw_misses'] == 410", "rawstats['native_removed'] == 410 and rawstats['raw_misses'] == 0"),
    ("rawstats['final_raw_bytes_before_close'] == 16473784320", "LOCAL < rawstats['final_raw_bytes_before_close'] <= CAP"),
    ("ready['raw_owner_bytes'] == 16473784320", "ready['raw_owner_bytes'] == LOCAL"),
    ("        cap = (plan['budget']['GPU_memory_MiB'][str(rank)]-1024)*2**20",
     "        layer_stats = validate_layer_stats(raw)\n        cap = (plan['budget']['GPU_memory_MiB'][str(rank)]-1024)*2**20"),
    ("per_rank.append({'rank':rank,", "per_rank.append({'rank':rank,'layer_sharded_binding':layer_stats,"),
    ("'CLOSED_GPU_ACCUM_UPDATE1_METADATA_RUNTIME_PASS_TENSOR_INTEGRITY_PENDING'",
     "'CLOSED_SHARDED_INNER_MLP_REPLAY_UPDATE1_METADATA_PASS_TENSOR_INTEGRITY_PENDING'"),
    ("'CPU12/math2 and earned CPU24/math4 are separate timing cohorts; no controlled speedup.'",
     "'Inner-MLP-checkpoint bypass and earned F CPU-activation are separate cohorts; timings are diagnostic, no controlled speedup.'"),
)


def effective_close_source():
    source = inspect.getsource(base.close)
    current = source
    for before, after in SEAMS:
        require(current.count(before) == 1 and after not in current, "Exact retained reader seam")
        current = current.replace(before, after, 1)
    inverse = current
    for before, after in reversed(SEAMS):
        require(inverse.count(after) == 1, "Exact retained reader inverse seam")
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, "Whole retained metadata-reader inverse")
    ast.parse(current)
    return current


namespace = {**vars(base), **globals()}
exec(compile(effective_close_source(), __file__ + ":retained_metadata_only_inverse", "exec"), namespace)


def close(review, meta):
    require(review["source_hash_scope"] == "reused_root_actual_pre_dispatch_source_hash_evidence", "Explicit original admission evidence reuse")
    plan, manifest = meta.pinned(review["GPU_AP"]), meta.pinned(review["GPU_MF"])
    prep = meta.read(PREP)
    require(plan["job_label"] == "sft31_current_sharded_inner_MLP_replay_update1_resume_20261010_v1"
            and plan["layer_sharded_binding"] == {**prep["layer_sharded_binding"], "root_admitted": True, "source_review_passed": True}
            and plan["inner_mlp_replay"] == {**prep["inner_mlp_replay"], "root_admitted": True, "source_review_passed": True}
            and plan["worker_arguments_by_arm"]["candidate"][plan["worker_arguments_by_arm"]["candidate"].index("--activation-storage") + 1] == "gpu",
            "Exact admitted inner-MLP-only GPU-activation original1 workload")
    proof = meta.pinned(plan["source_check"]["proof"])
    require(proof["schema"] == "large_SFT_sharded_inner_MLP_replay_source_scalar_proof_v1"
            and proof["passed"] and proof["rendered_training_source_sha256"]
            == plan["source_check"]["executed_training_source_sha256"]
            == "7202210bceea98bd0ef3c137ce4f948e2dedb8e014f40ef06037f7048b056a7b"
            and proof["candidate_module_source_sha256"] == plan["source_check"]["candidate_module_source_sha256"] == MLP_MODULE_SHA
            and proof["candidate_forward_source_sha256"] == plan["source_check"]["candidate_forward_source_sha256"] == MLP_FORWARD_SHA,
            "Actual MLP proof.rendered/PREP.executed and external MLP source witnesses join")
    archive = source_archive_join(review, meta, plan, manifest)
    result = namespace["close"](review, meta)
    result["postrun_source_archive_closure"] = review["postrun_source_archive_closure"]
    result["source_archive_scope"] = "Pinned root actual current/archive full-source pass reused; this reader does no source-registry or archive rehash"
    result["source_archive_current_bytes"] = archive.get("current_bytes")
    result["source_archive_archived_bytes"] = archive.get("archived_bytes")
    if result["runtime_metadata_closure_passed"]:
        job = ROOT / "benchmarks/results/training_perf/gpu_queue/jobs" / plan["job_label"]
        require(meta.read(job / "worker/candidate/result.json")["activation_storage"] == "gpu",
                "Actual runtime GPU activation storage, not just prepared argv")
        witnesses = archive["actual_all6_executed_source_witnesses"]
        require(len(witnesses) == 12 and all(set(ref) == {"path", "bytes", "sha256"} for ref in witnesses)
                and len({ref["path"] for ref in witnesses}) == 12, "All12 actual postsource metadata witnesses")
        witness_by_path = {ref["path"]: ref for ref in witnesses}
        require(len(result["per_rank"]) == 6, "All six completed MLP ranks")
        for rank, row in enumerate(result["per_rank"]):
            require(row["rank"] == rank, "Rank ordered MLP result")
            artifact = job / "worker/candidate" / f"inner-MLP-checkpoint-bypass-rank{rank}.json"
            packed = job / "worker/candidate" / f"packed-retention-rank{rank}.json"
            require(str(artifact) in witness_by_path and str(packed) in witness_by_path,
                    "Exact current rank MLP and packed-retention postsource witnesses")
            meta.pinned(witness_by_path[str(packed)])
            row["inner_MLP_checkpoint_bypass"] = validate_MLP_receipt(meta.pinned(witness_by_path[str(artifact)]), rank)
        receipt = meta.read(job / "receipt.json")
        result["outer_queue_job_scope"] = {"wall_seconds": receipt["wall_seconds"], "board_energy": None,
                                           "started_utc": receipt.get("started_utc"), "finished_utc": receipt.get("finished_utc")}
        loop = result["measured_loop_diagnostic"]
        require(loop["seconds"] > 0 and loop["joules"] >= 0, "Measured loop board-energy scope")
        result["loop_derived_six_board_mean_watts"] = loop["joules"] / loop["seconds"]
        result["measurement_comparability"] = {"throughput_comparable": False, "baseline_gain_pct": None,
                                               "time_to_equivalent_quality": None, "DRAM_bandwidth": None, "PCIe_bandwidth": None}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--root-review", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"tensor_payload_bytes":0,"GPU_calls":0}')
        return
    require(args.root_review and args.output and not args.output.exists(), "Root-bound append-only output")
    require(os.sched_getaffinity(0) == {46} and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
            "Root assigned CPU46, one thread, no CUDA")
    resource.setrlimit(resource.RLIMIT_AS, (COST["RAM_bytes"], COST["RAM_bytes"]))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("90s metadata-only closure")))
    signal.alarm(COST["wall_seconds"])
    meta, began = Metadata(), time.monotonic()
    try:
        review = meta.read(args.root_review)
        meta.read(__file__, review["reader"])
        require(review["source_review_passed"] is True and review["cost"] == COST, "Exact held reader source/cost review")
        try:
            result = close(review, meta)
        except (ValueError, KeyError, FileNotFoundError) as error:
            result = {"status": "SHARDED_INNER_MLP_REPLAY_UPDATE1_METADATA_CLOSURE_HELD", "runtime_metadata_closure_passed": False,
                      "failure": {"type": type(error).__name__, "message": str(error)[:4096]},
                      "limits": ["Missing/mismatched evidence remains unknown; no numerical/quality rejection inferred."]}
        result.update(schema="sharded_inner_MLP_replay_update1_metadata_runtime_closure_v1",
                      closed_UTC=datetime.now(timezone.utc).isoformat(), qualification=QUALIFICATION,
                      actual_metadata=meta.pins, logical_metadata_source_bytes=meta.bytes,
                      tensor_payload_bytes_read=0, raw_trace_bytes_read=0, framework_imports=0, GPU_calls=0,
                      CPU_seconds=time.monotonic() - began)
        require(not any(k in sys.modules for k in ("torch", "triton", "numpy", "transformers", "safetensors", "vllm")), "No framework imports")
        encoded = json.dumps(result, indent=2) + "\n"
        require(len(encoded.encode()) <= COST["report_bytes"], "Bounded compact report")
        with args.output.open("x") as stream:
            stream.write(encoded)
        print(json.dumps({"status": result["status"], "CPU_seconds": result["CPU_seconds"], "output": str(args.output)}))
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
