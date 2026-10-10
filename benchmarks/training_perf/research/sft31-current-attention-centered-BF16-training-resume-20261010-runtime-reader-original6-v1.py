"""Default-off source/archive and metadata closure; no tensor/trace opens."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "sft31-current-attention-centered-BF16-training-resume-20261010-"
PREP = HERE / (PREFIX + "prepare-original6-v1.json")
JOB_LABEL = "sft31_current_centered_BF16_attention_original6_resume_20261010_v1"
HELPER = HERE / "sft31-current-sharded-MLP-replay-resume-20261010-runtime-reader-v1.py"
HELPER_SHA = "ab91138ba31405fb0dcb371fa89e7fe7216941cdbc64d28854aeef95b9117596"
COST = dict(CPU=46, math_threads=1, RAM_bytes=4*2**30, wall_seconds=90,
            source_phase_seconds=60, source_archive_bytes=128*2**20,
            max_single_source_bytes=16*2**20, metadata_source_bytes=32*2**20,
            tensor_payload_bytes=0, raw_trace_bytes=0, report_bytes=2*2**20)
QUALIFICATION = dict.fromkeys(("numerical", "pilot", "performance", "broader_quality",
                              "sustained", "time_to_equivalent_quality", "hardware_limit"), False)


def require(ok, message):
    if not ok: raise ValueError(message)


def helper_module():
    require(hashlib.sha256(HELPER.read_bytes()).hexdigest() == HELPER_SHA, "Exact retained metadata helper")
    spec = importlib.util.spec_from_file_location("earned_MLP_metadata_helpers_only", HELPER)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.base.COST = COST
    return module


helper = helper_module()
Metadata = helper.Metadata

BATCH_SHA256 = [
    "7b41825e25280365bc0e011f4558ce0fd17dfd2bfcefb95f90c6132e45f928c3",
    "38c3660e5c425f36664aff76307ed36ac7d990648037bd1a2ca7b125334316d0",
    "8f87807fa42f37ff03854ad1965edab2abdfbef9f0ebf5d1b8d81fe7b3eda203",
    "8c2bdbda3ff5ae892e2e59b02602e5b418ae4a179f46d02db4df56dd4bb25fa6",
    "d42b2a32d6ffd6c543c88b229aec6c8e0003831a97987615bb5409e168713310",
    "3241361395b50c0e829eba1acdfb6a05491a93de27d8e7f70df59fc9b626b9e0"]
INPUT_TOKENS = [9581,9212,9781,10412,10267,9657]
TARGET_TOKENS = [417,432,377,374,409,356]


def private_metadata_validator(name, seams):
    # Reuse actual retained scalar validators with exact count-only inverses.
    node = next(n for n in ast.parse(HELPER.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)
    source=ast.get_source_segment(HELPER.read_text(),node)
    for old,new in seams:
        require(source.count(old)==1,"Unique retained metadata count seam")
        source=source.replace(old,new)
    bindings=dict(vars(helper))
    exec(compile(source,str(HELPER)+":original6_count_only","exec"),bindings)
    return bindings[name]


validate_layer_stats = private_metadata_validator("validate_layer_stats", [
    ('raw["actual_training_updates"] == 1','raw["actual_training_updates"] == 6'),
    ('[[0, "forward"], [0, "backward"], [1, "forward"], [1, "backward"]]','[[i, phase] for i in range(7) for phase in ("forward","backward")]'),
    ('== 240','== 840'),('== 1400','== 4900'),('<= 237','<= 827'),('<= 236','<= 826'),
    ('"layer_visits": 240','"layer_visits": 840'),('"private_VJP_calls": 1400','"private_VJP_calls": 4900'),
    ('Original four phases/240 visits/1400 private VJPs','Original14 phases/840 visits/4900 private VJPs')])
validate_MLP_receipt = private_metadata_validator("validate_MLP_receipt", [
    ('== 1400','== 4900'),('== 240','== 840')])


def validate_trajectory(rows, child):
    require(len(rows)==7,"Exact warm0 plus six genuine Adam rows")
    child_start,child_end=(datetime.fromisoformat(child[k]) for k in ("started_utc","finished_utc"))
    gaps=[];last_end=None
    for i,row in enumerate(rows):
        batch=max(0,i-1)
        require(row["repetition"]==i and row["warmup"] is (i==0) and not row["profiled"]
                and row["batch_index"]==batch and row["batch_sha256"]==BATCH_SHA256[batch]
                and row["optimizer_step"]==max(1,i) and row["global_input_tokens"]==INPUT_TOKENS[batch]
                and row["global_target_tokens"]==TARGET_TOKENS[batch]
                and type(row["nonzero_lora_a_gradient_count"]) is int
                and (row["nonzero_lora_a_gradient_count"]==0 if i<=1 else row["nonzero_lora_a_gradient_count"]>0)
                and math.isfinite(row["global_loss_contribution"]) and math.isfinite(row["adapter_grad_norm"])
                and row["adapter_grad_norm"]>0,"Original warm/reset, batches0..5, Adam1..6 and later LoRA_A gradients")
        start,end=(datetime.fromisoformat(row[k]) for k in ("started_utc","ended_utc"))
        require(start.tzinfo is not None and end.tzinfo is not None and child_start<=start<end<=child_end,
                "Each genuine update UTC bracket inside actual child")
        if last_end is not None:
            require(last_end<=start,"Original ordered updates, no overlapping same-rank intervals")
            if i>=2:gaps.append((start-last_end).total_seconds())
        last_end=end
    require(rows[0]["gradient_sha256"]==rows[1]["gradient_sha256"]
            and rows[0]["adapter_grad_norm"]==rows[1]["adapter_grad_norm"]
            and rows[0]["global_loss_contribution"]==rows[1]["global_loss_contribution"],"Exact warm-reset same-batch diagnostic")
    return dict(batches=list(range(6)),Adam_steps=list(range(1,7)),inter_update_gap_seconds=gaps,
                later_nonzero_LoRA_A_gradients=True,scope="Actual source/rows; Adam scalar tensor values independently unknown")


class SourcePass:
    def __init__(self):
        self.bytes, self.pins, self.began = 0, {}, time.monotonic()

    def sha(self, path):
        path = Path(path).resolve(); key = str(path)
        if key not in self.pins:
            require(path.suffix not in (".safetensors", ".npy", ".npz", ".pt", ".pth"), "No tensor/reference payload hashing")
            require(not path.name.endswith(".trace.json"), "No raw Chrome trace hashing")
            before = path.stat()
            require(before.st_size <= COST["max_single_source_bytes"], "16MiB one source cap")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda:stream.read(2**20), b""):
                    self.bytes += len(block)
                    require(self.bytes <= COST["source_archive_bytes"]
                            and time.monotonic()-self.began <= COST["source_phase_seconds"], "Bounded unique source/archive phase")
                    digest.update(block)
            after = path.stat()
            require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns) ==
                    (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns), "Source stable during fresh hash")
            self.pins[key] = dict(path=key,bytes=before.st_size,sha256=digest.hexdigest())
        return self.pins[key]["sha256"]


def source_close(review, meta, plan, manifest, job, receipt):
    require(receipt["exit_code"] == 0 and not receipt.get("timed_out") and not receipt.get("resource_violation"),
            "Successful actual C0 required before postrun source closure")
    fresh = SourcePass(); meta.source_pass = fresh; current, archived = {}, {}
    for name,digest in manifest["source_sha256"].items():
        require(fresh.sha(name) == digest, "Current pinned source changed: " + name)
        current[name] = fresh.pins[str(Path(name).resolve())]
        if digest not in archived:
            path = job / "sources" / digest
            require(fresh.sha(path) == digest, "Executed queue archive source mismatch")
            archived[digest] = fresh.pins[str(path.resolve())]
    return dict(schema="actual_centered_original6_current_archive_source_closure_v1",passed=True,
        job_label=plan["job_label"],AP=review["GPU_AP"],MF=review["GPU_MF"],
        current_and_archived_sources_closed=True,source_count=len(current),unique_archives=len(archived),
        source_registry_sha256=hashlib.sha256(json.dumps(manifest["source_sha256"],sort_keys=True,separators=(",",":")).encode()).hexdigest(),
        current_bytes=sum(x["bytes"] for x in current.values()),archive_bytes=sum(x["bytes"] for x in archived.values()),
        logical_hash_read_bytes=fresh.bytes,wall_seconds=time.monotonic()-fresh.began,
        source_file_pins=list(fresh.pins.values()),scope="One fresh named-source hash per unique path, no tensor/trace/reference values; logical reads, not physical disk traffic.")


def manual_receipt(attention, runtime, rank):
    expected = {"forward":{"local":100,"global":20},"backward":{"local":50,"global":10}}
    require(attention["rank"] == rank and attention["mode"] == "candidate"
            and attention["completed_original6_export"] and attention["all_owned_class_and_flags_restored"]
            and not attention["cleanup_errors"] and not attention["primary_failure_retained"]
            and not attention["observer_instrumentation"] and attention["training_updates_expected"] == 6
            and len(attention["manual_attention_scopes"]) == 1, "Actual complete NEW manual attention receipt")
    scope = attention["manual_attention_scopes"][0]
    require(scope["rank"] == rank and scope["mode"] == "candidate" and scope["completed"]
            and scope["manual_calls"] == {str(i):expected for i in range(7)} and scope["regions_restored"] == 1260
            and scope["manual_mm_ledger"] == dict(forward_mm=70560,backward_mm=154560,
                FP32_output_mm=225120,BF16_input_mm=225120,analytic_one_key_rows=13440,KV_group_adds=30240,outer_KV_adds=23520)
            and scope["registry_restored"] and scope["native_class_unchanged"]
            and not scope["secondary_errors"] and not scope["cleanup_errors"]
            and scope["no_P_retention"] and scope["all_qualification_held"]
            and runtime["final_flags"] == [False]*5, "Actual840FW/420VJP/1260restores/225120mm and owned cleanup")
    require(0 < scope["maximum_logical_saved_QKV_bytes"] <= 79953920, "Actual original QKV logical memory geometry")
    return {k:scope[k] for k in ("manual_calls","regions_restored","manual_mm_ledger",
            "maximum_logical_saved_QKV_bytes","registry_restored","native_class_unchanged","no_P_retention")}


def close(review, meta):
    require(review["root_authorized_after_C0"] is True, "Root must authorize actual post-C0 metadata/source phases")
    plan, manifest, admission = (meta.pinned(review[k]) for k in ("GPU_AP","GPU_MF","GPU_source_admission"))
    prep = meta.read(PREP)
    require(plan["job_label"] == JOB_LABEL == manifest["label"] and plan["endpoint_updates"] == {"candidate":6}
            and not plan["default_off"] and plan["dispatch_allowed"], "Actual NEW original six-update admission")
    mutable = {"default_off","dispatch_allowed","source_sha256","hold_reason","layer_sharded_binding","inner_mlp_replay","centered_attention"}
    require(all(plan[k] == value for k,value in prep.items() if k not in mutable)
            and all(plan[k] == {**prep[k],"root_admitted":True,"source_review_passed":True}
                    for k in ("layer_sharded_binding","inner_mlp_replay","centered_attention")), "Protected workload/flags/source/count/cost declaration")
    require(manifest["source_sha256"] == {**plan["source_sha256"],review["GPU_AP"]["path"]:review["GPU_AP"]["sha256"]}
            and admission["AP"] == review["GPU_AP"] and admission["MF"] == review["GPU_MF"]
            and admission["actual_worker_admission_passed"] and admission["actual_pristine_historical_admission_passed"]
            and admission["actual_queue_validation_passed"], "Actual root NEW and pristine APIs/queue admission")
    job = ROOT / "benchmarks/results/training_perf/gpu_queue/jobs" / JOB_LABEL; active = job / "worker/candidate"
    outer, receipt = meta.read(job/"launch.json"), meta.read(job/"receipt.json")
    require(meta.read(job/"job.json",review["GPU_MF"]) == manifest and outer["job_sha256"] == review["GPU_MF"]["sha256"]
            and outer["source_sha256"] == manifest["source_sha256"]
            and outer["command"] == receipt["command"] == [x.replace("{output}",str(job/"worker")) for x in manifest["command"]], "Actual canonical MF/queue argv/source join")
    if receipt["exit_code"] != 0 or receipt.get("timed_out") or receipt.get("resource_violation"):
        return dict(status="CLOSED_CENTERED_ORIGINAL6_RUNTIME_FAILURE_QUALIFICATION_UNKNOWN",runtime_metadata_closure_passed=False,
                    actual_outer_receipt=meta.pins[str(job/"receipt.json")],failure=receipt,
                    limits=["Failure is retained; missing downstream state, quality and timing remain unknown."])
    require(receipt["reason"] == "completed" and 0 < receipt["wall_seconds"] <= 300
            and manifest["kind"] == "diagnostic" and manifest["diagnostic_timing"]
            and manifest["gpus"] == outer["gpus"] == receipt["gpus"] == list(range(6))
            and manifest["cpu_threads"] == 24 and manifest["worker_threads"] == 4
            and manifest["max_ram_gib"] == 180 and manifest["timeout_seconds"] == 300
            and manifest["max_gpu_memory_mib"] == plan["budget"]["GPU_memory_MiB"]
            and manifest["environment"] == {"CUBLAS_WORKSPACE_CONFIG":":4096:8"}
            and outer["environment"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8", "Actual exclusive all6 workspace/resource bounds")
    source = source_close(review,meta,plan,manifest,job,receipt)
    summary, inner, child, config, result = [meta.read(p) for p in (job/"worker/result.json",active/"launch.json",active/"receipt.json",active/"config.json",active/"result.json")]
    require(inner["command"] == child["command"] == [x.replace("{output}",str(active)) for x in plan["held_commands"]["rank"]]
            and child["exit_code"] == 0 and inner["controller_pid"] == outer["pid"]
            and config["outer_job"] == str(job) and config["outer_plan_sha256"] == inner["outer_plan_sha256"]
            == child["plan_SHA256"] == review["GPU_AP"]["sha256"]
            and result["uuids"] == inner["uuids"] == outer["uuids"] == plan["GPU_UUIDs"], "Actual child/controller/plan/UUID joins")
    require(summary["status"] == "CENTERED_BF16_ATTENTION_ORIGINAL6_COMPLETED_ALL_QUALIFICATION_HELD"
            and summary["original_first_productive_update"] and summary["productive_Adam_updates"] == 6
            and summary["warmup_reset_preserved"] and not summary["GPU_accumulation_candidate"]
            and summary["centered_BF16_attention_candidate"] and summary["common_attention_forward_changed"]
            and summary["GPU_activation_storage"] and summary["layer_sharded_raw_storage"] and summary["inner_MLP_checkpoint_bypassed"]
            and summary["original_final_CPU_casts_preserved"] is False and summary["order"] == ["candidate"], "Truthful NEW learner summary")
    core = meta.pinned(plan["centered_attention"]["core_preparation"])
    prior_AP = meta.pinned(core["prerequisites"]["current_MLP_actual_AP"])
    prior = meta.pinned(plan["attention_prerequisites"]["current_MLP_runtime"])
    old_active = ROOT / "benchmarks/results/training_perf/gpu_queue/jobs" / prior_AP["job_label"] / "worker/candidate"
    old_result = meta.pinned(prior["actual_metadata"][str(old_active/"result.json")])
    proof = meta.pinned(plan["source_check"]["proof"])
    require(proof["passed"] and proof["executed_training_source_sha256"] == plan["source_check"]["executed_training_source_sha256"]
            == "d773a7ab1e7c8071e510cda044f2a7e8a3f1afc356978c0efc80365510dcc141", "Actual source proof/PREP/body join")
    scope = result["measurement_scope"]
    require(result["workload"] == "SFT" and result["model"] == "31b" and result["world_size"] == 6
            and result["full_adapter_export"] and result["profiled_repetition"] is None and result["trajectory"]
            and not result["diagnostic_timing"] and result["activation_storage"] == "gpu"
            and scope["measured_batch_indices"] == list(range(6)) and scope["batch_sha256"] == BATCH_SHA256 and scope["warmup_batch_index"] == 0
            and scope["state_protocol"] == old_result["measurement_scope"]["state_protocol"]
            and result["inputs_sha256"] == old_result["inputs_sha256"]
            and all(result[k] == old_result[k] for k in ("lora_rank","lora_alpha","precision","attention","activation_storage","checkpoint_cache","native_prepared_cache","native_host_input_cache","softmax","assignment","example_order"))
            and result["source_sha256"] == plan["selected_worker_sha256"]
            and result["checkpoint_header_sha256"] == plan["checkpoint_identity"]["header_sha256"]
            and result["checkpoint_bytes"] == plan["checkpoint_identity"]["bytes"], "Matching original objective/checkpoint/examples/masks/state schedule")
    loop = result["measured_loop"]
    require(plan["expected_original6_counts"]["global_input_tokens"] == sum(INPUT_TOKENS)
            and plan["expected_original6_counts"]["global_target_tokens"] == sum(TARGET_TOKENS)
            and plan["expected_original6_counts"]["original_useful_model_training_FLOPs"] == 7229557560377344, "Exact declared original6 useful work")
    require(loop["updates"] == 6 and loop["input_tokens"] == 58910 and loop["target_tokens"] == 2365
            and loop["useful_model_training_flops_estimate_total"] == 7229557560377344
            and loop["seconds"] > 0 and loop["joules"] >= 0, "Six actual original batches useful numerator/loop scope")
    require(review["lease_provider"]["path"] == str(helper.base.PROVIDER), "Exact retained lease validator source")
    node, bindings = helper.base.witness_function(meta,review["lease_provider"]["sha256"])
    bindings.update(JOB=job,MF_SHA=review["GPU_MF"]["sha256"])
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(helper.base.PROVIDER)+":retained_witness","exec"),bindings)
    rows_out=[]; clocks=[]; board_intervals=[]
    for rank in range(6):
        runtime,startup,boot,ready,grouped,raw,attention,state,rank_rows,MLP = [meta.read(active/name) for name in
            (f"packed-retention-rank{rank}.json",f"lease-startup-rank{rank}.json",f"rank{rank}.boot.json",
             f"GPU-accum-update1-ready-rank{rank}.json",f"GPU-accum-update1-grouped-binding-rank{rank}.json",
             f"raw-resident-route-rank{rank}.json",f"centered-attention-original6-backward-rank{rank}.json",
             f"rank{rank}.training-state.json",f"rank{rank}.json",f"inner-MLP-checkpoint-bypass-rank{rank}.json")]
        actual,old_actual = result["per_rank"][rank],old_result["per_rank"][rank]
        require(runtime["rank"] == startup["rank"] == boot["rank"] == actual["rank"] == rank
                and runtime["completed"] and runtime["mode"] == "candidate" and runtime["endpoint_updates"] == startup["endpoint_updates"] == 6
                and runtime["entry_sha256"] == startup["entry_sha256"] == plan["source_sha256"][str(HERE/(PREFIX+"worker-original6-v1.py"))]
                and runtime["executed_SFT_source_sha256"] == proof["executed_training_source_sha256"]
                and runtime["source_sha256"] == plan["source_sha256"] and runtime["Torch_threads"] == 4
                and runtime["plan_sha256"] == startup["plan_sha256"] == review["GPU_AP"]["sha256"]
                and runtime["actual_UUID"].removeprefix("GPU-").lower() == plan["GPU_UUIDs"][rank].removeprefix("GPU-").lower(), "Actual rank source/thread/UUID")
        require(runtime["queue_ancestor_lease_witness"] == startup["queue_ancestor_lease_witness"] and boot["token"] == config["token"], "Actual rank boot/ancestor witness join")
        bindings["validate_witness"](runtime["queue_ancestor_lease_witness"],boot,inner,outer,plan,{p:r["sha256"] for p,r in meta.pins.items()})
        require(actual["initial_adapter_sha256"] == old_actual["initial_adapter_sha256"]
                and actual["parameter_names"] == old_actual["parameter_names"] and rank_rows["rows"] == actual["rows"]
                and len(actual["rows"]) == 7, "Rank-specific original initial220 and real warm/productive rows")
        trajectory = validate_trajectory(actual["rows"], child)
        current=actual['rows'][1];clock_start=datetime.fromisoformat(current['started_utc']);clock_end=datetime.fromisoformat(actual['rows'][6]['ended_utc'])
        child_start=datetime.fromisoformat(child['started_utc']);child_end=datetime.fromisoformat(child['finished_utc'])
        require(child_start<=clock_start<clock_end<=child_end and clock_start.tzinfo is not None and clock_end.tzinfo is not None,
                'Actual productive row UTC bracket within child')
        clocks.append((clock_start,clock_end));board_intervals.append(actual['measured_loop_energy'])
        manual = manual_receipt(attention,runtime,rank)
        layer = validate_layer_stats(raw); mlp = validate_MLP_receipt(MLP,rank)
        cache,rawstats,gstats = runtime["original_native_final_cache"],raw["stats"],grouped["stats"]
        require(cache["GPU_current_layer_bytes"] == cache["CPU_input_layout_bytes"] == cache["GPU_projection_entries"] == 0
                and cache["GPU_peak_layer_bytes"] <= 306561024 and runtime["original_native_methods_restored"]
                and rawstats["native_removed"] == 410 and rawstats["raw_misses"] == rawstats["FSDP_native_weights"] == 0
                and rawstats["trainable_parameter_objects"] == 220 and rawstats["head_alias"] and rawstats["full_raw_preload_completed"]
                and grouped["completed"] and grouped["binding_sha256"] == plan["grouped_forward_reuse"]["binding"]["sha256"]
                and gstats["MLP_methods_restored"] and gstats["reuse"]["methods_restored"]
                and gstats["reuse"]["retained_cache_empty_after_close"] and ready["raw_owner_bytes"] == helper.LOCAL
                and ready["grouped_MLP_bindings"] == 60, "Raw410/grouped/native cache lifetime cleanup")
        cap=(plan["budget"]["GPU_memory_MiB"][str(rank)]-1024)*2**20
        require(runtime["allocator_cap_bytes"] == cap and 0 < runtime["peak_allocated_bytes"] <= runtime["peak_reserved_bytes"] <= cap
                and runtime["peak_RSS_bytes"] <= 180*2**30, "Actual per-board allocator/RSS fit")
        helper.base.state_descriptors(state,rank,actual["parameter_names"])
        require(state == meta.pinned(prior["actual_metadata"][str(old_active/f"rank{rank}.training-state.json")]), "Same220+660 Adam descriptor geometry, values unknown")
        tensor=active/f"rank{rank}.training-state.safetensors";require(tensor.is_file() and tensor.stat().st_size>0,"Export presence/stat only")
        current,oldgrad=actual["rows"][1],old_actual["rows"][1]
        rows_out.append(dict(rank=rank,initial220_rank_specific_exact=True,manual_attention=manual,layer_shards=layer,inner_MLP=mlp,
            peak_allocated_bytes=runtime["peak_allocated_bytes"],peak_reserved_bytes=runtime["peak_reserved_bytes"],allocator_cap_bytes=cap,
            gradient_SHA256=current["gradient_sha256"],prior_MLP_gradient_SHA256=oldgrad["gradient_sha256"],gradient_hash_equal_diagnostic=current["gradient_sha256"]==oldgrad["gradient_sha256"],
            global_norm=current["adapter_grad_norm"],prior_MLP_global_norm=oldgrad["adapter_grad_norm"],
            productive_step_seconds=[r["step_seconds"] for r in actual["rows"][1:]],Adam_step_source_and_rows=list(range(1,7)),Adam_scalar_values=None,
            original_six_trajectory=trajectory,
            productive_started_utc=current['started_utc'],productive_ended_utc=actual['rows'][6]['ended_utc'],measured_loop_board_energy=actual['measured_loop_energy'],
            state_file_stat_bytes=tensor.stat().st_size,state_independent_finite=None))
    terminal=active/"adapters.full.safetensors";require(terminal.is_file() and terminal.stat().st_size>0,"Full220 terminal export stat only")
    require(0 < child["whole_child_wall_seconds"] <= 270 and summary["controller_seconds"] <= 285
            and summary["peak_tree_RSS_bytes"] <= 180*2**30
            and all(summary["peak_board_increment_MiB"][str(i)] <= plan["budget"]["GPU_memory_MiB"][str(i)] for i in range(6)),"Actual child/controller/RSS/NVML caps")
    require(loop['seconds']==max(e['seconds'] for e in board_intervals) and loop['joules']==sum(e['joules'] for e in board_intervals)
            and all(set(e['per_gpu_joules'])=={plan['GPU_UUIDs'][rank]} for rank,e in enumerate(board_intervals)),
            'Six actual board loop intervals reproduce producer max-duration and summed energy')
    start_min,start_max=min(c[0] for c in clocks),max(c[0] for c in clocks)
    end_min,end_max=min(c[1] for c in clocks),max(c[1] for c in clocks)
    require(start_max<end_min,'All6 productive UTC row intervals overlap')
    clock_scope=dict(productive_row_union_started_utc=start_min.isoformat(),productive_row_union_finished_utc=end_max.isoformat(),
        productive_row_union_seconds=(end_max-start_min).total_seconds(),all6_productive_overlap_seconds=(end_min-start_max).total_seconds(),
        start_spread_seconds=(start_max-start_min).total_seconds(),end_spread_seconds=(end_max-end_min).total_seconds(),
        denominator_scope='Original producer uses maximum per-rank loop NVML interval; exact common-boundary sampler coverage is absent.',
        energy_scope='Sum of six actual per-board loop intervals, whose endpoints can differ; producer NVML board counters include idle/wait and exclude CPU/RAM/PSU.')
    canonical_peak=1124100000000000
    producer_mfu=loop['useful_model_training_flops_estimate_total']/(canonical_peak*loop['seconds'])*100
    require(math.isclose(loop['estimated_mfu_pct_of_nominal_dense_bf16'],producer_mfu,rel_tol=1e-12,abs_tol=1e-12),
            'Producer MFU matches fixed useful numerator/nominal peak within scalar representation rounding')
    union_seconds=clock_scope['productive_row_union_seconds']
    union_mfu=loop['useful_model_training_flops_estimate_total']/(canonical_peak*union_seconds)*100
    union_tokens_per_second=loop['input_tokens']/union_seconds
    return dict(status="CLOSED_CENTERED_BF16_ORIGINAL6_METADATA_PASS_STATE_VALUES_UNKNOWN",runtime_metadata_closure_passed=True,
        source_archive_closure=source,per_rank=rows_out,measured_loop_diagnostic=loop,measured_loop_scope=result["measurement_scope"],
        all6_productive_UTC_union_MFU_percent=union_mfu,all6_productive_UTC_union_input_tokens_per_second=union_tokens_per_second,
        all6_productive_UTC_union_scope='Six updates/all6 UTC span from earliest productive row1 start through latest row6 end INCLUDING inter-update checks/gaps; original useful work/full6board nominal peak. Board-energy intervals remain separately scoped.',
        canonical_allocated_nominal_peak_FLOPs_per_second=canonical_peak,producer_MFU_fixed_peak_check_passed=True,
        loop_derived_six_board_watts=loop["joules"]/loop["seconds"],productive_UTC_clock_scope=clock_scope,common600s_boundary_or_sample_coverage=None,
        whole_child_seconds=child["whole_child_wall_seconds"],whole_child_board_energy=child["complete_child_board_energy"],
        outer_queue_seconds=receipt["wall_seconds"],outer_queue_started_utc=outer["started_utc"],outer_queue_finished_utc=receipt.get("finished_utc"),outer_queue_board_energy=None,
        terminal_stat_bytes=terminal.stat().st_size,independent_terminal_and_Adam6_finite=None,
        throughput_comparable=False,comparable_gain_pct=None,DRAM_bandwidth=None,PCIe_bandwidth=None,time_to_equivalent_quality=None,
        limits=["New common-forward/VJP arithmetic; old pilot reuse prohibited.","Reduced gradient/hash/norm differences are diagnostics, not numerical accuracy decisions.",
                "Producer finite/export and six genuine Adam row evidence; no tensor bytes, independent Adam6 finite/scalar values or fresh quality read.",
                "Loop, child and queue scopes are separate; six-update timing cannot qualify controlled gain or600s sustained MFU."])


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--run",action="store_true");parser.add_argument("--root-review",type=Path);parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if not args.run:print('{"default_off":true,"tensor_payload_bytes":0,"GPU_calls":0}');return
    require(args.root_review and args.output and not args.output.exists(),"Root-bound append-only actual readout")
    require(os.sched_getaffinity(0)=={46} and os.environ.get("CUDA_VISIBLE_DEVICES")==""
            and all(os.environ.get(k)=="1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")),"CPU46/math1/noCUDA")
    resource.setrlimit(resource.RLIMIT_AS,(COST["RAM_bytes"],)*2);signal.alarm(COST["wall_seconds"])
    meta,began=Metadata(),time.monotonic()
    review=meta.read(args.root_review);meta.read(__file__,review["reader"])
    require(review["source_review_passed"] and review["cost"]==COST,"Root-reviewed exact reader/cost")
    try:result=close(review,meta)
    except (ValueError,KeyError,FileNotFoundError) as error:
        result=dict(status="CENTERED_ORIGINAL6_METADATA_CLOSURE_HELD",runtime_metadata_closure_passed=False,
                    failure=dict(type=type(error).__name__,message=str(error)[:4096]),limits=["Missing/mismatched evidence remains unknown."])
    result.update(schema="centered_BF16_original6_metadata_closure_v1",closed_utc=datetime.now(timezone.utc).isoformat(),
        qualification=QUALIFICATION,actual_metadata=meta.pins,metadata_logical_read_bytes=meta.bytes,
        tensor_reference_rawtrace_payload_bytes=0,framework_imports=0,GPU_calls=0,wall_seconds=time.monotonic()-began)
    result['source_phase_logical_hash_read_bytes']=meta.source_pass.bytes if hasattr(meta,'source_pass') else 0
    result['summed_counted_logical_read_bytes']=meta.bytes+result['source_phase_logical_hash_read_bytes']
    require(not any(k in sys.modules for k in ("torch","triton","numpy","transformers","safetensors","vllm")),"No framework imports")
    encoded=json.dumps(result,sort_keys=True,indent=2)+'\n';require(len(encoded.encode())<=COST['report_bytes'],"Bounded readout")
    with args.output.open('x') as stream:stream.write(encoded)
    print(json.dumps({k:result[k] for k in ('status','runtime_metadata_closure_passed','wall_seconds')}));signal.alarm(0)


if __name__=="__main__":main()
