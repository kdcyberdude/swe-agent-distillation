"""Default-off profile source/metadata closure. Trace stat only; no payload opens."""
import argparse, ast, hashlib, importlib.util, json, math, os, resource, signal, sys, time
from datetime import datetime, timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX="sft31-current-attention-centered-BF16-training-resume-20261010-"
BASE=HERE/(PREFIX+"runtime-reader-original6-v2.py")
BASE_SHA="4685e6ba65b2d5a42c0896666940ba9c7a84cf06d17683fadf3306f03ae77048"
PREP=HERE/(PREFIX+"profile-preparation-v1.json")
JOB_LABEL="sft31_current_centered_BF16_attention_original6_profile_rank2_resume_20261010_v1"
EXPECTED_BODY="6a08d29ca18a8a1791dcdc52460011a45ca0ab583e97179a8d6f6de063d736d5"
COST=dict(CPU=46,math_threads=1,RAM_bytes=4*2**30,wall_seconds=90,source_phase_seconds=60,
 source_archive_bytes=128*2**20,max_single_source_bytes=16*2**20,metadata_source_bytes=32*2**20,
 tensor_payload_bytes=0,raw_trace_bytes=0,report_bytes=2*2**20)

def require(ok,message):
    if not ok:raise ValueError(message)

require(hashlib.sha256(BASE.read_bytes()).hexdigest()==BASE_SHA,"Frozen actual original6 reader")
spec=importlib.util.spec_from_file_location("frozen_centered_original6_metadata_provider",BASE)
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
ROOT,QUALIFICATION=base.ROOT,base.QUALIFICATION
base.helper.base.COST=COST
Metadata=base.Metadata

CLOSE_SEAMS=(
 ('admission["actual_new_worker_admission_passed"]','admission["actual_NEW_profile_admission_passed"]'),
 ('admission["actual_pristine_Adam1_admission_passed"]','admission["actual_pristine_original6_admission_passed"]'),
 ('admission["actual_queue_validate_passed"]','admission["actual_queue_validation_passed"]'),
 ('"CENTERED_BF16_ATTENTION_ORIGINAL6_COMPLETED_ALL_QUALIFICATION_HELD"','"CENTERED_BF16_ATTENTION_ORIGINAL6_PROFILE_RANK2_COMPLETED_ALL_QUALIFICATION_HELD"'),
 ('and summary["original_first_productive_update"]','and summary["rank2_complete_update_profile"] and summary["diagnostic_timing"]\n            and summary["original_first_productive_update"]'),
 ('proof["executed_training_source_sha256"]','proof["rendered_training_source_sha256"]'),
 ('"d773a7ab1e7c8071e510cda044f2a7e8a3f1afc356978c0efc80365510dcc141"','EXPECTED_BODY'),
 ('result["profiled_repetition"] is None','result["profiled_repetition"] == 1'),
 ('not result["diagnostic_timing"]','result["diagnostic_timing"] is True'),
 ('trajectory = validate_trajectory(actual["rows"], child)','trajectory = validate_trajectory(actual["rows"], child, rank)'),
 ('PREFIX+"worker-original6-v1.py"','PREFIX+"profile-worker-v1.py"'),
 ('"CLOSED_CENTERED_BF16_ORIGINAL6_METADATA_PASS_STATE_VALUES_UNKNOWN"','"CLOSED_CENTERED_BF16_ORIGINAL6_PROFILE_METADATA_PASS_STATE_VALUES_UNKNOWN"'),
 ('"CLOSED_CENTERED_ORIGINAL6_RUNTIME_FAILURE_QUALIFICATION_UNKNOWN"','"CLOSED_CENTERED_ORIGINAL6_PROFILE_RUNTIME_FAILURE_QUALIFICATION_UNKNOWN"'))
TRAJECTORY_SEAMS=(
 ('def validate_trajectory(rows, child):','def validate_trajectory(rows, child, rank):'),
 ('and not row["profiled"]','and row["profiled"] is (rank==2 and i==1)'))

def lifted(name,seams):
    source=BASE.read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    original=ast.get_source_segment(source,node);changed=original
    for before,after in seams:
        expected=2 if before=='proof["executed_training_source_sha256"]' else 1
        require(changed.count(before)==expected,"Unique exact profile reader seam: "+before)
        changed=changed.replace(before,after)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before)
    require(inverse==original,"Whole retained function inverse")
    return original,changed

_TRAJECTORY_ORIGINAL,_TRAJECTORY=lifted("validate_trajectory",TRAJECTORY_SEAMS)
_CLOSE_ORIGINAL,_CLOSE=lifted("close",CLOSE_SEAMS)
_namespace={**vars(base),**globals()}
exec(compile(_TRAJECTORY,str(__file__)+":profile_row_predicate","exec"),_namespace)
exec(compile(_CLOSE,str(__file__)+":profile_close","exec"),_namespace)
retained_profile_close=_namespace["close"]
validate_trajectory=_namespace["validate_trajectory"]

def validate_companion(companion,boot,actual,child,trace_stat,plan):
    require(companion["schema"]=="sft31_complete_update_scalar_sources_v1" and companion["rank"]==2
      and companion["pid"]==boot["pid"] and companion["boot_id"]==boot["boot_id"]
      and companion["profile_update"]==1 and companion["executed_source_fork_sha256"]==EXPECTED_BODY,
      "Actual selected pid/boot/rank/update/source companion")
    require(companion["original_methods_restored"] is True and companion["tensor_values_captured"]==0
      and companion["tensor_references_retained"]==0 and companion["new_CUDA_synchronization_calls"]==0
      and companion["prefetch_policy_modified"] is False
      and all(companion[k] is False for k in ("record_shapes","with_stack","profile_memory","FunctionEvent_decoding","key_averages_table")),
      "Successful guarded export after hooks restored; no shapes/tensors/extra synchronization")
    calls=companion["module_calls"]
    require(0<len(calls)<=plan["profile"]["owned_call_cap"],"Bounded actual scalar observer calls")
    for i,c in enumerate(calls):
        require(c["ordinal"]==i and c["rank"]==2 and c["repetition"]==1 and c["input_metadata"]==[]
          and c["source_phase"] in ("forward","backward"),"Rank2 update1 scalar-only call ancestry")
    fill=companion["deterministic_fill_uninitialized_scope"]
    require(all(type(fill[k]) is bool for k in ("before_profile","first_manual_forward","first_manual_backward","after_restore"))
      and fill["policy_mutated_by_observer"] is False,"Read-only actual installed fill property captures")
    anchors=companion["clock_anchors"];row=actual["rows"][1]
    start=datetime.fromisoformat(row["started_utc"]);end=datetime.fromisoformat(row["ended_utc"])
    require(start<=end and start>=datetime.fromisoformat(child["started_utc"])
      and end<=datetime.fromisoformat(child["finished_utc"]),"Selected profiled row inside child")
    clock=[]
    for label in ("before_profile","after_profile"):
        a=anchors[label]
        require(all(type(a[k]) is int for k in ("monotonic_before_ns","realtime_ns","monotonic_after_ns"))
          and a["monotonic_before_ns"]<=a["monotonic_after_ns"],"Host anchors bracket without device join")
        utc=datetime.fromtimestamp(a["realtime_ns"]/1e9,timezone.utc)
        require(start<=utc<=end,"Profile anchor within actual selected update UTC row")
        clock.append(a["realtime_ns"])
    require(clock[0]<clock[1],"Ordered actual profile host anchors")
    require(0<trace_stat["size"]==companion["trace_bytes"]<=plan["profile"]["trace_cap_bytes"]
      and 0<=companion["trace_write_seconds"]<=270,"Trace stat/export cap; payload unopened")
    return dict(rank=2,pid=companion["pid"],boot_id=companion["boot_id"],source=EXPECTED_BODY,
      restored_export_guard_and_C0=True,owned_manual_counts=plan["profile"]["manual_profile_counts"],
      manual_count_evidence_scope="Actual worker export requires120FW/60VJP and both owned/retained registry restoration before this companion can be written; counts are not separately serialized.",
      scalar_module_call_count=len(calls),scalar_module_property_count=len(companion["module_properties"]),
      deterministic_fill_uninitialized_scope=fill,clock_anchors=anchors,trace=trace_stat,
      trace_write_seconds=companion["trace_write_seconds"],trace_SHA256=None,raw_trace_read_bytes=0,
      complete_profile_scope="Source-defined rank2 productive update1 includesFW/BW/gradient-validation/norm-allreduce/clip/Adam/final barrier+sync. No trace events parsed in this closure.")

def close(review,meta):
    require(review["GPU_AP"]["path"]==str(HERE/(PREFIX+"profile-admitted-plan-v1.json"))
      and review["GPU_MF"]["path"]==str(HERE/(PREFIX+"profile-queue-manifest-v1.json")),"Canonical new profile AP/MF")
    out=retained_profile_close(review,meta)
    if not out["runtime_metadata_closure_passed"]:return out
    plan=meta.pinned(review["GPU_AP"]);manifest=meta.pinned(review["GPU_MF"])
    require(len(manifest["source_sha256"])==454 and manifest["max_artifact_bytes"]==2*2**30
      and plan["profile"]["manual_profile_counts"]=={"forward":120,"backward":60}
      and plan["profile"]["complete_update"] is True and plan["profile"]["selected_rank"]==2,
      "Exact454-source rank2 full-update observer plan")
    active=ROOT/"benchmarks/results/training_perf/gpu_queue/jobs"/JOB_LABEL/"worker/candidate"
    companion=meta.read(active/"rank2.critical-modules.json")
    require(meta.pins[str(active/"rank2.critical-modules.json")]["bytes"]<=8*2**20,"8MiB scalar companion cap")
    require(not any((active/f"rank{i}.critical-modules.json").exists() or (active/f"rank{i}.trace.json").exists()
      for i in range(6) if i!=2),"Only selected rank2 exports observer artifacts")
    trace=active/"rank2.trace.json";st=trace.stat()
    trace_stat=dict(path=str(trace),dev=st.st_dev,ino=st.st_ino,size=st.st_size,mtime_ns=st.st_mtime_ns)
    result=meta.read(active/"result.json");boot=meta.read(active/"rank2.boot.json");child=meta.read(active/"receipt.json")
    boot={**boot,"boot_id":meta.read(active/"packed-retention-rank2.json")["queue_ancestor_lease_witness"]["boot_id"]}
    out["rank2_profile_observer"]=validate_companion(companion,boot,result["per_rank"][2],child,trace_stat,plan)
    out["source_archive_closure"]["schema"]="actual_centered_original6_profile_current_archive_source_closure_v1"
    out["profile_timings_diagnostic_only"]=True
    out["limits"].append("Profile export/instrumentation occurs within six-update job; these timings are not controlled speed or600s sustained qualification. Current saved Adam6/terminal values not independently scanned. Trace inventory is stat only; fill=True does not establish fill cost without separately admitted source-correlated parsing.")
    return out

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--run",action="store_true");parser.add_argument("--root-review",type=Path);parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if not args.run:print('{"default_off":true,"GPU_calls":0,"trace_payload_bytes":0}');return
    require(args.root_review and args.output and not args.output.exists(),"Root-bound append-only closure")
    require(os.sched_getaffinity(0)=={46} and os.environ.get("CUDA_VISIBLE_DEVICES")==""
      and all(os.environ.get(k)=="1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")),"CPU46/math1/noCUDA")
    resource.setrlimit(resource.RLIMIT_AS,(COST["RAM_bytes"],)*2);signal.alarm(COST["wall_seconds"])
    meta,began=Metadata(),time.monotonic();review=meta.read(args.root_review);meta.read(__file__,review["reader"])
    require(review["source_review_passed"] and review["cost"]==COST,"Actual root review/exact cost")
    try:out=close(review,meta)
    except (ValueError,KeyError,FileNotFoundError) as error:
        out=dict(status="CENTERED_ORIGINAL6_PROFILE_METADATA_CLOSURE_HELD",runtime_metadata_closure_passed=False,
          failure=dict(type=type(error).__name__,message=str(error)[:4096]),limits=["Missing evidence remains unknown; no trace or tensor retries."])
    out.update(schema="centered_BF16_original6_profile_metadata_closure_v1",closed_utc=datetime.now(timezone.utc).isoformat(),
      qualification=QUALIFICATION,actual_metadata=meta.pins,metadata_logical_read_bytes=meta.bytes,
      source_phase_logical_hash_read_bytes=meta.source_pass.bytes if hasattr(meta,"source_pass") else 0,
      tensor_reference_rawtrace_payload_bytes=0,framework_imports=0,GPU_calls=0,wall_seconds=time.monotonic()-began)
    out["summed_counted_logical_read_bytes"]=out["metadata_logical_read_bytes"]+out["source_phase_logical_hash_read_bytes"]
    require(not any(k in sys.modules for k in ("torch","triton","numpy","transformers","safetensors","vllm")),"No framework imports")
    data=json.dumps(out,sort_keys=True,indent=2)+"\n";require(len(data.encode())<=COST["report_bytes"],"Bounded readout")
    with args.output.open("x") as stream:stream.write(data)
    print(json.dumps({k:out[k] for k in ("status","runtime_metadata_closure_passed","wall_seconds")}));signal.alarm(0)

if __name__=="__main__":main()
