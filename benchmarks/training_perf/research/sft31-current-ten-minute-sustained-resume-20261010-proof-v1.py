"""CPU45 bounded source/scalar proof; no frameworks, GPU or tensor references."""
import ast
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-ten-minute-sustained-resume-20261010-"
FILES = {
    "selected": "sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py",
    "row": "sft31_row_only_cached6_isolated_perf_rank_resume_20261009_v1.py",
    "raw_entry": "sft31-current-raw-resident-training-resume-20261009-entry-v3.py",
    "GPU_entry": "sft31-current-GPU-accum-full-update1-resume-20261010-entry-v1.py",
    "binding": "sft31-current-P2P-layer-sharded-owner-resume-20261010-training-binding-v1.py",
    "binding2": "sft31-current-P2P-layer-sharded-owner-resume-20261010-training-binding-v2.py",
    "V4_entry": "sft31-current-P2P-layer-sharded-owner-resume-20261010-training-entry-v4.py",
    "MLP_entry": "sft31-current-sharded-MLP-replay-resume-20261010-entry-v1.py",
    "MLP_installer": "sft31-current-sharded-MLP-replay-resume-20261010-installer-v1.py",
    "strict": "sft31-current-raw-q59-localization-resume-20261010-strict-backward-helper-v1.py",
    "dispatch": "sft31-current-GPU-resident-backward-resume-20261010-installer-v1.py",
    "schedule": "../varying_input.py", "energy": "../energy.py",
    "runtime": "sft31-current-sharded-MLP-replay-resume-20261010-runtime-reader-result-v1.json",
    "finite": "sft31-current-sharded-MLP-replay-resume-20261010-state-finite-actual-closure-v1.json",
}
CHECKS, BYTES = {}, 0


def check(ok, name):
    if not ok: raise AssertionError(name)
    CHECKS[name] = True


def fails(fn, name):
    try: fn()
    except (ValueError, AssertionError): CHECKS[name] = True
    else: raise AssertionError(name)


def read(path):
    global BYTES
    data = path.read_bytes()
    BYTES += len(data)
    check(BYTES <= 32 * 1024**2, "source_and_corpus_read_cap")
    return data.decode()


def load(path):
    ns = {"__file__": str(path), "__name__": path.stem}
    exec(compile(read(path), str(path), "exec"), ns)
    return NS(**ns)


def main():
    start = time.perf_counter(); signal.alarm(85)
    check(os.sched_getaffinity(0) == {45} and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
          and resource.getrlimit(resource.RLIMIT_AS)[0] <= 512 * 1024**2
          and all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")),
          "CPU45_empty_CVD_math1_AS512MiB")
    candidate, installer = load(HERE/(PREFIX+"candidate-v1.py")), load(HERE/(PREFIX+"installer-v1.py"))
    sources = {key: read(HERE/name) for key,name in FILES.items()}
    corpus_path = HERE/"sft-quality-preparation-v1/sft_31b_short_varying_quality_v1.json"
    corpus_source = read(corpus_path); document = json.loads(corpus_source)
    check(hashlib.sha256(corpus_source.encode()).hexdigest() == "0c72e3f0ea50e61c16c287a0b56c7e040c8c24eca0844ebed61496d8c2747fa8",
          "original_six_batch_corpus_pin")
    schedule_ns = {}
    exec(compile(sources["schedule"], "exact_frozen_scalar_schedule", "exec"), schedule_ns)
    schedule = schedule_ns["BatchSchedule"](document)
    batches = [{"index": i, "sha256": schedule.hashes[i], "global_input_tokens": b["global_input_tokens"],
                "global_target_tokens": b["global_target_tokens"],
                "per_rank": [{"rank": rank, "input_tokens": len(e["input_ids"]), "target_tokens": e["target_tokens"],
                              "instance_id": e["source"]["instance_id"], "repo": e["source"]["repo"]}
                             for rank,e in enumerate(b["examples"])]} for i,b in enumerate(schedule.batches)]
    check(all(1024 < e["input_tokens"] <= 2048 for b in batches for e in b["per_rank"]), "all_original_rank_batches_in_same_two_query_chunk_range")
    check(hashlib.sha256(sources["MLP_entry"].encode()).hexdigest() == "7410379a6e7e1c50f295a4620c8b53ec2f283596cc101cdd66b0dd3cf20537aa",
          "successful_MLP_only_route_pin")
    runtime, finite = json.loads(sources["runtime"]), json.loads(sources["finite"])
    check(runtime["runtime_metadata_closure_passed"] and finite["tensor_integrity_passed"] and finite["passed"]
          and not any(runtime["qualification"].values()) and not any(finite["qualification"].values()),
          "actual_MLP_runtime_finite_prerequisite_only_no_quality_inheritance")
    current = installer.assemble_current(sources)
    changed = installer.loop_source(current)
    binding = installer.binding_source(sources["binding"])
    strict = installer.strict_source(sources["strict"])
    dispatch = installer.dispatch_source(sources["dispatch"])
    entry = installer.entry_source(sources["GPU_entry"])
    check(changed.count("optimizer.step()") == current.count("optimizer.step()") == 1
          and changed.count("loss.backward()") == current.count("loss.backward()") == 1
          and "reset = not args.trajectory or repetition <= 1" in changed,
          "original_FW_BW_clip_Adam_body_and_single_reset_preserved")
    # The actual Scope cleanup body is untouched, including failed joins and
    # fallback owner/group release. V2's two secondary seams remain unchanged.
    def scope_close(source):
        tree = ast.parse(source)
        factory = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="make_scope_module")
        cls = next(n for n in factory.body if isinstance(n,ast.ClassDef) and n.name=="Scope")
        node = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="close")
        return ast.get_source_segment(source,node)
    check(scope_close(binding) == scope_close(sources["binding"]), "actual_failed_cleanup_device_stream_group_semantics_unchanged")
    check('secondaries.append' in sources["binding2"] and 'retain_secondaries' in sources["binding2"],
          "frozen_V2_primary_and_both_secondary_semantics_required")
    cohort = candidate.SustainedCohort(batches,enabled=True)
    generated = cohort.repetitions()
    check(next(generated) == 0, "warmup_separate")
    cohort.complete(0,{"optimizer_step":1}, {}, {})
    cohort.begin({"utc":"scalar-start","monotonic":1000,"six_board_snapshot":"scalar-only"})
    optimizer_step = 0  # original warmup Adam discarded
    for step in generated:
        optimizer_step += 1
        batch = batches[(step-1)%6]
        cohort.marker(step,(step-1)%6,batch["sha256"],"a"*64,batch["global_target_tokens"])
        row = {"repetition":step,"optimizer_step":optimizer_step,"batch_index":(step-1)%6,
               "batch_sha256":batch["sha256"],"global_input_tokens":batch["global_input_tokens"],
               "global_target_tokens":batch["global_target_tokens"],"useful_model_training_flops_estimate":1000.,
               "started_utc":(datetime(2026,10,10,tzinfo=timezone.utc)+timedelta(seconds=42*(step-1)+.1)).isoformat(),
               "ended_utc":(datetime(2026,10,10,tzinfo=timezone.utc)+timedelta(seconds=42*step-.2)).isoformat()}
        elapsed = 42.*step
        cohort.complete(step,row,{"seconds":elapsed+.2,"utc":"scalar-end"},
                        {"step":step,"status":int(elapsed>=600),"root_complete_seconds":elapsed})
    summary = cohort.finish()
    check(cohort.completed_updates == 15 and summary["productive_seconds"] == 630.2
          and [r["batch_index"] for r in cohort.rows] == [i%6 for i in range(15)]
          and cohort.rows[-2]["root_complete_seconds"] < 600 <= cohort.rows[-1]["root_complete_seconds"],
          "continuous_original_order_genuine_Adam_steps_first_complete_after_600")
    fails(lambda: cohort.complete(15,cohort.rows[-1],{"seconds":630.2},{"step":15,"status":1,"root_complete_seconds":630}),
          "redundant_replay_not_counted")
    off = candidate.SustainedCohort(batches)
    fails(lambda: next(off.repetitions()),"default_off_cannot_run_learner")
    short = candidate.SustainedCohort(batches,enabled=True); short.begin({"utc":"s"})
    fails(lambda: short.complete(1,{**cohort.rows[0],"optimizer_step":2},{"seconds":42},
                                {"step":1,"status":0,"root_complete_seconds":42}),"skipped_Adam_step_rejected")
    fails(lambda: short.marker(1,1,batches[1]["sha256"],"a"*64,batches[1]["global_target_tokens"]),"reordered_corpus_rejected")
    fails(lambda: short.complete(1,cohort.rows[0],{"seconds":901},
                                {"step":1,"status":-1,"root_complete_seconds":901}),"productive_900s_bound_rejected")
    bounded = candidate.SustainedCohort(batches,enabled=True)
    it=bounded.repetitions(); next(it); bounded.begin({"utc":"scalar"})
    for step in range(1,513):
        check(next(it)==step,"bounded_generator_monotonic")
        batch=batches[(step-1)%6]
        row={**cohort.rows[0],"repetition":step,"optimizer_step":step,"batch_index":(step-1)%6,
             "batch_sha256":batch["sha256"],"global_input_tokens":batch["global_input_tokens"],
             "global_target_tokens":batch["global_target_tokens"]}
        bounded.complete(step,row,{"seconds":step*.5},{"step":step,"status":0,"root_complete_seconds":step*.5})
    fails(lambda: next(it),"max_updates_cannot_silently_qualify")
    broadcast_value=[]
    def broadcast(value,src):
        if value.data[0]: broadcast_value[:]=value.data
        else: value.data[:]=broadcast_value
    class ScalarVector:
        def __init__(self,data):self.data=list(data)
        def tolist(self):return self.data
    torch=NS(float64="scalar",tensor=lambda data,**kw:ScalarVector(data))
    dist=NS(broadcast=broadcast)
    root=candidate.root_stop_decision(torch,dist,0,None,15,630)
    check(all(candidate.root_stop_decision(torch,dist,rank,None,15,590)==root for rank in range(1,6)),
          "all_ranks_take_root_stop_decision_despite_local_clock_difference")
    rows = [[dict(r) for r in cohort.rows] for rank in range(6)]
    accounting = candidate.account(rows,630.2,1e12,{"seconds":630.2,"joules":None,"mean_gpu_board_watts":None})
    check(accounting["useful_flops"] == 90000 and accounting["shorter_update_aligned_windows"]
          and accounting["DRAM_bandwidth"] is None and accounting["PCIe_bandwidth"] is None
          and accounting["board_energy"]["joules"] is None and len(accounting["inter_update_gaps_seconds"]) == 14,
          "full_elapsed_useful_work_short_windows_same_power_interval_unknown_bandwidth")
    fails(lambda: candidate.account(rows,630.2,1e12,{"seconds":630.}),"mismatched_board_power_interval_rejected")
    rows[1][1]["optimizer_step"]=1
    fails(lambda: candidate.account(rows,630.2,1e12,None),"crossrank_replay_cannot_inflate_MFU")
    # Actual transformed LayerProtocol accepts the dynamic corpus phase order
    # and checks completed counts against the actual optimizer update count.
    clsnode = next(n for n in ast.parse(binding).body if isinstance(n,ast.ClassDef) and n.name=="LayerProtocol")
    ns={"require":candidate.require,"_sustained_runtime":cohort}
    exec(compile(ast.Module(body=[clsnode],type_ignores=[]),"scalar_actual_phase_protocol","exec"),ns)
    owner=NS(active=True,begin_phase=lambda phase:None,device=None,visits=[None]*1920,visit_index=60,
             gather_calls_started=1889,gather_calls_returned=1889)
    protocol=ns["LayerProtocol"](NS(text_model=NS(layers=[None]*60)),owner,[None]*410,None,None)
    for step in range(16):
        for phase in ("forward","backward"):protocol.phase(phase,step,0 if step==0 else (step-1)%6)
    protocol.layer_calls,protocol.private_VJP_calls=1920,11200
    check(protocol.close(True)["methods_and_private_class_restored"],"actual_dynamic_phase_and_terminal_counts_pass")
    check(candidate.expected_counts(1)["raw_gathers"]==237 and candidate.expected_counts(512)["private_VJPs"]==359100,
          "warm_plus_N_counts_and_hard_512_bound")
    check(not any(n in sys.modules for n in ("torch","triton","numpy","safetensors")),"zero_framework_GPU_tensor_trace_checkpoint_archive_reads")
    check(time.perf_counter()-start<90 and BYTES<32*1024**2,"proof_resource_bounds")
    pins={str((HERE/FILES[k]).resolve()):{"bytes":len(v.encode()),"sha256":hashlib.sha256(v.encode()).hexdigest()} for k,v in sources.items()}
    result={"passed":all(CHECKS.values()),"checks":CHECKS,"elapsed_seconds":time.perf_counter()-start,
            "source_and_corpus_bytes":BYTES,"max_rss_KiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "CPU":45,"CVD":"","math_threads":1,"address_space_limit":resource.getrlimit(resource.RLIMIT_AS)[0],
            "framework_imports":0,"GPU_calls":0,"tensor_reference_payload_reads":0,"sources":pins,
            "assembled_current_training_source_sha256":hashlib.sha256(current.encode()).hexdigest(),
            "proposed_training_source_sha256":hashlib.sha256(changed.encode()).hexdigest(),
            "default_off":True,"dispatch_allowed":False,"GPU_worker_built":False,
            "qualification":{"numerical":False,"training_quality":False,"sustained_MFU":False,"hardware_bandwidth_power":False},
            "scalar_simulation_not_measurement":True}
    inventory={"selected_worker":pins[str((HERE/FILES["selected"]).resolve())],"corpus":{"path":str(corpus_path),
        "bytes":len(corpus_source.encode()),"sha256":hashlib.sha256(corpus_source.encode()).hexdigest(),"format":document["format"],
        "batches":batches,"epoch_global_input_tokens":sum(b["global_input_tokens"] for b in batches),
        "epoch_global_target_tokens":sum(b["global_target_tokens"] for b in batches),"instances":36}}
    (HERE/(PREFIX+"inventory-v1.json")).write_text(json.dumps(inventory,indent=2)+"\n")
    (HERE/(PREFIX+"proof-v1.json")).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ("passed","elapsed_seconds","source_and_corpus_bytes","max_rss_KiB","GPU_worker_built")}))


if __name__=="__main__":main()
