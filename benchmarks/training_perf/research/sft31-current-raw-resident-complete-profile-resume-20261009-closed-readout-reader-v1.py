"""Default-off closed raw-profile inventory and one rank/update streaming read."""
import argparse
import ast
from collections import Counter,defaultdict
from datetime import datetime,timezone,timedelta
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import threading
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX="sft31-current-raw-resident-complete-profile-resume-20261009-"
PREP=HERE/(PREFIX+"closed-readout-preparation-v1.json")
AP=HERE/(PREFIX+"closed-readout-admitted-plan-v1.json")
GPU_AP=HERE/(PREFIX+"admitted-plan-v1.json")
GPU_MF=HERE/(PREFIX+"manifest-admitted-v1.json")
JOB=ROOT/"benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_raw_resident_complete_update1_2_profile_resume_20261009_v1"
ART=JOB/"worker/candidate"
OLD=HERE/"sft31_current_cached6_profile_retained_readout_resume_20261009_v1.py"
INVENTORY=HERE/(PREFIX+"closed-readout-inventory-v1.json")
GPU_AP_SHA="63202fb25d4e63a5ee8bc59bf1cd7b137c7812370b29a18c81114697ec7d2ead"
GPU_MF_SHA="f58c58d704e955a379c1c80efe449b07610f5d17118ece68167e2fc60d1f4a98"


def require(value,message):
    if not value:raise ValueError(message)


def small(path):
    path=Path(path);require(path.stat().st_size<=4*2**20,"Small source/metadata cap: "+str(path));return path.read_bytes()


def pin(path):
    payload=small(path);return {"path":str(Path(path).resolve()),"bytes":len(payload),"sha256":hashlib.sha256(payload).hexdigest()}


def read(path):return json.loads(small(path))
def stat(path):
    x=Path(path).stat();return [x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns]

def write(path,value):
    payload=json.dumps(value,indent=2,allow_nan=False)+"\n";require(len(payload.encode())<=4*2**20,"Small append-only output cap")
    with Path(path).open("x") as stream:stream.write(payload)


def parser_source():
    source=small(OLD).decode();source=source[:source.index("\ndef main():")]
    changes=(("def recover(rank):","def recover(rank,update):"),
      ("path=ART/f'rank{rank}.trace.json'","path=ART/f'rank{rank}.update{update}.trace.json'"),
      ("int(match[2])==6","int(match[2])==update"),
      ("raw_count<=2000000","raw_count<=5000000"),
      ("launch_scopes={};direct=Counter()","launch_scopes={};launch_ancestors={};direct=Counter()"),
      ("            if candidates:\n                minimum=","            if candidates:\n                launch_ancestors[corr]=[v[2] for v in candidates]\n                minimum="),
      ("if k=='nccl' and '/_backward_prefetch/' in launch_scopes[corr]","if k=='nccl' and any('/_backward_prefetch/' in v for v in launch_ancestors.get(corr,()))"),
      ("source_label_count=len(labels),source_label_examples=","source_phase_annotations=[v for v in annotations if v[2] in (\"SFT/forward\",\"SFT/backward\",\"SFT31/gradient_validation_clip\",\"SFT31/norm_all_reduce\",\"SFT/optimizer\",\"SFT31/final_sync\")],source_labels=labels,source_label_count=len(labels),source_label_examples="),
      ("kernel_names.most_common(12)","kernel_names.most_common(50)"),
      ("metadata=[]\n", "metadata=[];kernel_descriptors={};descriptor_unknown=0\n"),
      ("            gpu.append((a,b,name,kind,args.get('correlation'),args.get('External id'),args.get('device')))\n", "            gpu.append((a,b,name,kind,args.get('correlation'),args.get('External id'),args.get('device')))\n            require(len(gpu)<=1000000 and len(runtime)<=1000000 and len(annotations)<=100000,'Bounded compact trace maps')\n            if cat=='kernel':\n                descriptor={'name':name,**{k:args[k] for k in ('grid','block','registers per thread','shared memory','device','stream') if k in args}}\n                key=json.dumps(descriptor,sort_keys=True)\n                if key in kernel_descriptors:kernel_descriptors[key]['events']+=1\n                elif len(kernel_descriptors)<1024:kernel_descriptors[key]={'descriptor':descriptor,'events':1}\n                else:descriptor_unknown+=1\n"),
      ("top_executed_kernel_sums_seconds=","actual_kernel_launch_descriptors=list(kernel_descriptors.values()),kernel_descriptor_overflow_events=descriptor_unknown,top_executed_kernel_sums_seconds="))
    for before,after in changes:
        require(source.count(before)==1,"Exact inherited one-pass parser seam");source=source.replace(before,after,1)
    return source,changes


class Trace:
    """Installed C event iterator, one hash pass, bounded small header/footer."""
    def __init__(self,path):self.path=Path(path);self.meta=None;self.sha256=None
    def __iter__(self):
        import ijson.backends.yajl2_c as backend
        import re
        from collections import deque
        digest=hashlib.sha256();first=[];last=deque();head_bytes=tail_bytes=read_bytes=0
        with self.path.open("rb") as stream:
            class Hashed:
                def read(self,n):
                    nonlocal head_bytes,tail_bytes,read_bytes
                    require(0<=n<=1024*1024,"Bounded C JSON chunk request")
                    block=stream.read(n)
                    if block:
                        digest.update(block);read_bytes+=len(block)
                        if head_bytes<1024*1024:
                            piece=block[:1024*1024-head_bytes];first.append(piece);head_bytes+=len(piece)
                        last.append(block);tail_bytes+=len(block)
                        while tail_bytes>1024*1024 and len(last)>1:tail_bytes-=len(last.popleft())
                    return block
            try:
                for event in backend.items(Hashed(),"traceEvents.item",use_float=True):
                    require(isinstance(event,dict),"Object trace event");yield event
            except backend.common.JSONError as error:raise ValueError("Incomplete/invalid streamed trace: "+str(error)) from error
        require(read_bytes==self.path.stat().st_size,"One complete hash/parser pass")
        head=b"".join(first).decode("utf-8");tail=b"".join(last).decode("utf-8")
        match=re.search(r'"traceEvents"\s*:\s*\[',head);require(match,"Actual trace header array within first1MiB")
        header=head[:match.end()-1]
        candidates=list(re.finditer(r'\]\s*[,}]',tail));require(len(candidates)<=100000,"Bounded footer candidates")
        for closing in candidates:
            try:metadata=json.loads(header+"[]"+tail[closing.start()+1:])
            except json.JSONDecodeError:continue
            require(isinstance(metadata,dict) and metadata.get("traceEvents")==[],"Actual trace top-level metadata")
            self.meta=metadata;break
        require(self.meta is not None,"Complete bounded actual trace footer")
        self.sha256=digest.hexdigest()


def lifted():
    source,_=parser_source();scope={"__file__":str(OLD),"__name__":"held_raw_complete_stream_parser"}
    exec(compile(source,str(OLD)+":raw_profile_scope","exec"),scope);scope["ART"]=ART;scope["Trace"]=Trace
    return scope


def inventory():
    evidence=[]
    def get(path):
        evidence.append(pin(path));return read(path)
    plan,mf,outer,launch,job=(get(p) for p in (GPU_AP,GPU_MF,JOB/"receipt.json",JOB/"launch.json",JOB/"job.json"))
    require(pin(GPU_AP)["sha256"]==GPU_AP_SHA and pin(GPU_MF)["sha256"]==GPU_MF_SHA,"Exact actual GPU AP/MF")
    require(job==mf and job["source_sha256"]==launch["source_sha256"] and launch["job_sha256"]==GPU_MF_SHA,"Actual source/manifest join")
    require(job["source_sha256"]=={**plan["source_sha256"],str(GPU_AP):GPU_AP_SHA},"Actual diagnostic source closure")
    require(outer["gpus"]==launch["gpus"]==list(range(6)) and "finished_utc" in outer,"Closed six-rank allocation receipt")
    operation_completed=outer["exit_code"]==0 and not outer["timed_out"]
    summary=get(JOB/"worker/result.json") if (JOB/"worker/result.json").exists() else None
    child=get(ART/"receipt.json") if (ART/"receipt.json").exists() else None
    result=get(ART/"result.json") if (ART/"result.json").exists() else None
    executed=get(JOB/"worker/executed-plan.json") if (JOB/"worker/executed-plan.json").exists() else None
    if executed is not None:require(executed==plan,"Actual executed GPU plan")
    if child is not None:require(child["plan_SHA256"]==GPU_AP_SHA,"Actual child AP pin")
    schedule_scope=False
    if result is not None:
        require(result["diagnostic_timing"] is True and result["world_size"]==6 and result["trajectory"] is True,"Actual diagnostic original trajectory")
        aggregate=result["aggregate"]
        require([r["repetition"] for r in aggregate]==[1,2] and [r["batch_index"] for r in aggregate]==[0,1],"Original firsttwo measured updates")
        scope={k:sum(r[k] for r in aggregate) for k in ("input_tokens","target_tokens","useful_model_training_flops_estimate")}
        require(scope=={"input_tokens":18793,"target_tokens":849,"useful_model_training_flops_estimate":2304212030357504},"Exact original scoped useful numerator")
        schedule_scope=True
    else:scope=None
    entries=[];witnesses=[]
    expected_source=plan["source_sha256"][str(HERE/(PREFIX+"worker-v1.py"))]
    expected_fork=read(HERE/(PREFIX+"source-proof-v1.json"))["generated_profile_source_sha256"]
    for rank in range(6):
        boot=get(ART/f"rank{rank}.boot.json");startup=get(ART/f"lease-startup-rank{rank}.json")
        require(boot["rank"]==startup["rank"]==rank and boot["pid"]==startup["rank_PID"] and startup["endpoint_updates"]==2 and startup["mode"]=="candidate" and startup["entry_sha256"]==expected_source and startup["plan_sha256"]==GPU_AP_SHA,"Actual rank source/PID/update binding")
        w=startup["queue_ancestor_lease_witness"]
        require(w["source_closure_exact"] is True and w["conflict_probes_blocked"]==7 and w["duplicate_lease_acquisition"] is False and w["rank_PID"]==boot["pid"] and w["outer_job_sha256"]==GPU_MF_SHA and w["outer_launch_sha256"]==pin(JOB/"launch.json")["sha256"],"Actual original seven ancestor ownership witnesses")
        require(len(w["lease_descriptors"])==7 and sorted(v["mode"] for v in w["lease_descriptors"].values())==["READ"]+["WRITE"]*6,"LABREAD plus physical six exclusiveGPU leases")
        witnesses.append(w)
        route_path=ART/f"raw-resident-route-rank{rank}.json"
        if route_path.exists():
            route=get(route_path);s=route["stats"]
            require(route["rank"]==rank and route["mode"]=="candidate" and route["phase"]=="training" and route["completed"] is True and s["native_removed"]==410 and s["FSDP_native_weights"]==0 and s["trainable_parameter_objects"]==220 and s["head_alias"] is True and s["raw_cap_bytes"]==s["raw_peak_bytes"]==16473784320 and s["full_raw_preload_completed"] and s["methods_restored"] and s["owned_raw_released"],"Actual completed raw410 owner220 lifetime scope")
        elif operation_completed:raise ValueError("Completed profile lacks raw owner lifecycle receipt")
        ranks=get(ART/f"rank{rank}.json") if (ART/f"rank{rank}.json").exists() else None
        if ranks is not None:
            require([r["repetition"] for r in ranks["rows"]]==[0,1,2] and [r["profiled"] for r in ranks["rows"]]==[False,True,True],"Actual warmup and exactly two profiled measured rows")
            if result is not None:require(ranks["rows"]==result["per_rank"][rank]["rows"],"Actual rank/aggregate row identity")
        for update in (1,2):
            cp=ART/f"rank{rank}.update{update}.critical-modules.json";tp=ART/f"rank{rank}.update{update}.trace.json"
            item={"rank":rank,"update":update,"companion_path":str(cp),"trace_path":str(tp),"companion_present":cp.exists(),"trace_present":tp.exists()}
            if cp.exists():
                c=get(cp);require(c["rank"]==rank and c["pid"]==boot["pid"] and c["profile_update"]==update and c["original_methods_restored"] is True and c["tensor_values_captured"]==c["tensor_references_retained"]==0 and c["GPU_clock_calibration_qualified"] is False,"Actual restored scalar companion scope")
                require(all(c[k] is False for k in ("record_shapes","with_stack","profile_memory","FunctionEvent_decoding","key_averages_table","prefetch_policy_modified")) and c["new_CUDA_synchronization_calls"]==0,"Original bounded passive profile policy")
                digest=c["executed_source_fork_sha256"]
                require(digest==expected_fork,"Same executed arithmetic/observer source across updates/ranks")
                item.update(companion_pin=pin(cp),source_call_count=len(c["module_calls"]),clock_anchors=c["clock_anchors"],hardware_snapshots=c["hardware_snapshots"],boot_id=c["boot_id"],executed_source_fork_sha256=digest)
            if tp.exists():
                require(tp.stat().st_size<=512*2**20,"Pertrace actual immutable byte cap")
                item["trace_stat"]=stat(tp)
                if cp.exists():require(c["trace_bytes"]==tp.stat().st_size,"Companion/trace bytes join")
            item["ready_for_bounded_trace_scan"]=item["companion_present"] and item["trace_present"]
            if ranks is not None:item["actual_update_row"]=ranks["rows"][update]
            entries.append(item)
    require(len({w["rank_PID"] for w in witnesses})==6 and len({(w["launch_PID"],w["launch_start_ticks"],w["boot_id"]) for w in witnesses})==1 and all(w["lease_descriptors"]==witnesses[0]["lease_descriptors"] for w in witnesses),"One actual source-bound six-rank owner")
    return {"schema":"raw_complete_profile_closed_inventory_v1","status":"CLOSED_PROFILE_METADATA_JOINED_TRACE_COVERAGE_PENDING" if operation_completed else "FAILED_PROFILE_METADATA_RETAINED_TRACE_COVERAGE_PENDING","outer_receipt":outer,"operation_completed":operation_completed,"source_and_lease_metadata_join":True,"original_two_update_scope_join":schedule_scope,"original_two_update_scope":scope,"all12_trace_companions_present":all(x["ready_for_bounded_trace_scan"] for x in entries),"total_trace_bytes":sum(x.get("trace_stat",[0,0,0,0])[2] for x in entries),"entries":entries,"evidence":evidence,"GPU_AP_SHA":GPU_AP_SHA,"GPU_MF_SHA":GPU_MF_SHA,"executed_source_fork_sha256":expected_fork,"GPU_clock_calibration_qualified":False,"numerical_pilot_performance_or_hardware_limit_qualification":False,"trace_reads":0}


def trace_read(rank,update,inventory_sha):
    require(pin(INVENTORY)["sha256"]==inventory_sha,"Exact already closed small metadata inventory")
    inv=read(INVENTORY);require(inv["source_and_lease_metadata_join"] is True and inv["GPU_AP_SHA"]==GPU_AP_SHA and inv["GPU_MF_SHA"]==GPU_MF_SHA,"Exact source-bound profile inventory")
    item=next(v for v in inv["entries"] if (v["rank"],v["update"])==(rank,update))
    selected={str(GPU_AP),str(GPU_MF),str(JOB/"receipt.json"),str(JOB/"launch.json"),str(JOB/"job.json"),str(ART/"receipt.json"),str(ART/"result.json"),str(ART/f"rank{rank}.json"),str(ART/f"lease-startup-rank{rank}.json"),str(ART/f"rank{rank}.boot.json"),item["companion_path"]}
    for evidence in inv["evidence"]:
        if evidence["path"] in selected:require(pin(evidence["path"])==evidence,"Selected closed metadata immutable since inventory")
    require(item["ready_for_bounded_trace_scan"] is True and stat(item["trace_path"])==item["trace_stat"],"Exact complete selected immutable trace")
    scope=lifted();row=scope["recover"](rank,update)
    require(stat(item["trace_path"])==item["trace_stat"],"Trace immutable through one pass")
    c=read(item["companion_path"]);labels=row.pop("source_labels")
    require(len(labels)==len(c["module_calls"])<=16384,"All actual trace/companion source labels")
    for call in c["module_calls"]:
        require(labels[call["ordinal"]]==dict(label=call["label"],phase=call["source_phase"],module_name=call["module_name"],module_class=call["module_class"]),"Actual exact ordinal/name/phase source join")
    phase_keys=("SFT/forward","SFT/backward","SFT31/gradient_validation_clip","SFT31/norm_all_reduce","SFT/optimizer","SFT31/final_sync")
    missing=[k for k in phase_keys if k not in row["source_group_metrics"]]
    a,b=(row["complete_update"][k] for k in ("start_trace_us","end_trace_us"))
    escaped=[v[2] for v in row["source_phase_annotations"] if not a<=v[0]<=v[1]<=b]
    row.update(status="ACTUAL_COMPLETE_PROFILE_TRACE_SOURCE_JOINED_GPU_CLOCK_UNQUALIFIED",update=update,inventory_sha256=inventory_sha,companion_pin=item["companion_pin"],actual_update_row=item.get("actual_update_row"),complete_phase_annotation_coverage={"required":list(phase_keys),"missing":missing,"all_present":not missing,"outside_complete_update":escaped,"all_inside":not escaped},module_call_metadata_scope="Exact scalar companion contains source dimensions, shape/stride/dtype/device and FSDP module/training state; tensor arithmetic remains unassessed.")
    shape_counts=Counter();native_groups=Counter();decoder_calls=0
    for call in c["module_calls"]:
        props=call["properties"]
        shape_counts[json.dumps({"class":call["module_class"],"phase":call["source_phase"],"properties":props,"inputs":call["input_metadata"]},sort_keys=True)]+=1
        if call["module_class"]=="native._native_forward":native_groups[(props["group_n"],props["group_k"])]+=1
        if call["module_class"]=="original.decode_weight":decoder_calls+=1
    row["actual_shape_precision_signatures"]=[{"signature":json.loads(k),"calls":v} for k,v in shape_counts.items()]
    row["native_source_minimum_storage_ledger"]=[{"group_n":n,"group_k":k,"logical_annotated_forward_calls":v,"raw_group_bytes_9NKdiv16":n*k*9//16,"BF16_group_W_bytes_2NK":n*k*2,"scope":"Storage lower bounds per represented group; logical calls can reuse grouped outputs/prepared cache. Not executed arithmetic or DRAM/PCIe traffic."} for (n,k),v in native_groups.items()]
    row["decoder_shape_gap"]={"source_annotated_calls":decoder_calls,"actual_percall_stem_NK":"unknown: current scalar decoder wrapper does not serialize its string stem; no inferred exact byte/FLOP accounting percall","precision_contract":"Pinned original W4 nibble/scales FP32 multiply then BF16 round; unchanged original incoming.matmul(W), verified operation prerequisite reused. No current fulltraining numerical/quality qualification."}
    base=row["trace_header"].get("baseTimeNanoseconds",row["trace_header"].get("baseTimeNs"))
    clock={"actual_trace_baseTime_ns":base,"GPU_clock_calibration_qualified":False,"CPU_anchors":item["clock_anchors"],"common_boot_id":item["boot_id"],"crossrank_GPU_ordering_qualified":False}
    if type(base) is int:
        full=row["complete_update"];bounds=[base+int(Decimal(str(full[k]))*1000) for k in ("start_trace_us","end_trace_us")]
        before,after=(item["clock_anchors"][k]["realtime_ns"] for k in ("before_profile","after_profile"))
        clock.update(observed_CPU_complete_update_ns=bounds,CPU_trace_within_capture_bracket=before<=bounds[0]<=bounds[1]<=after,observed_CPU_complete_update_IST=[datetime.fromtimestamp(t/1e9,timezone(timedelta(hours=5,minutes=30))).isoformat() for t in bounds],timestamp_precision="JSON trace microseconds converted via decimal strings; upstream float/time mapping error unknown")
    row["clock_join"]=clock;row["hardware_point_samples"]=item["hardware_snapshots"]
    row["limits"]=["Diagnostic profiler timing is not unprofiled speed; no numerical/pilot/broaderquality or hardware-limit promotion.","Temporal unions and overlaps are measured in this trace domain, not counterfactual removable delay. GPU trace idle is no tracked kernel/copy, not GPU availability.","Unique CUDA runtime correlation plus enclosing same-host-thread annotation only; ambiguous/missing launches, indirect callbacks/autograd ownership and dropped-event counts remain unknown.","All perrank GPU/crossrank clock calibration remains unknown despite CPU brackets/baseTime. Do not construct a calibrated distributed critical path.","Copy/NCCL intervals/declaredbytes are not DRAM/PCIe/riser wire utilization. Storage/minimum-byte metadata does not count physicaltransactions.","Before/after thermal/clock/allocator samples do not prove sustained twohour behavior. Kernel descriptors name actual launches; shape-specific throughput ceilings require separate hardware measurement/source proof."]
    return row


def admission(path):
    require(path==AP,"Exact root CPU admitted plan");prep,plan=read(PREP),read(AP)
    review=plan["root_source_admission"]
    require(prep["default_off"] is True and prep["dispatch_allowed"] is False and plan["default_off"] is False and plan["dispatch_allowed"] is True and set(plan)==set(prep)|{"root_source_admission"},"Explicit root CPU cost admission")
    require(all(plan[k]==v for k,v in prep.items() if k not in ("default_off","dispatch_allowed","source_sha256")),"Protected CPU source/cost/job")
    require(pin(review["path"])["sha256"]==review["sha256"],"Pinned independent CPU source review")
    require(plan["source_sha256"]=={**prep["source_sha256"],str(PREP):pin(PREP)["sha256"],review["path"]:review["sha256"]},"Exact source closure")
    for name,digest in plan["source_sha256"].items():require(pin(name)["sha256"]==digest,"CPU source unchanged")
    return plan


def main():
    cli=argparse.ArgumentParser();cli.add_argument("--run",action="store_true");cli.add_argument("--plan",type=Path);cli.add_argument("--phase",choices=("inventory","trace"));cli.add_argument("--rank",type=int,choices=range(6));cli.add_argument("--update",type=int,choices=(1,2));cli.add_argument("--inventory-sha");args=cli.parse_args()
    if not args.run:print('{"default_off":true,"framework_GPU_calls":0,"trace_reads":0}');return
    began=time.monotonic();hard=threading.Timer(120,lambda:os._exit(124));hard.daemon=True;hard.start()
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError("CPU110s")));signal.alarm(110)
    require(sorted(os.sched_getaffinity(0))==[45] and not os.environ.get("CUDA_VISIBLE_DEVICES") and all(os.environ.get(k)=="1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")),"CPU45/math1/noCUDA")
    require(os.environ.get("IJSON_BACKEND") in (None,"yajl2_c"),"Pinned installed C JSON backend only")
    admission(args.plan);require(args.phase,"Exact explicit CPU phase")
    output=INVENTORY if args.phase=="inventory" else HERE/(PREFIX+f"closed-readout-rank{args.rank}-update{args.update}-result-v1.json")
    require(not output.exists(),"Append-only CPU result")
    try:
        if args.phase=="inventory":result=inventory()
        else:
            require(args.rank is not None and args.update is not None and args.inventory_sha,"One exact rank/update and inventory pin")
            result=trace_read(args.rank,args.update,args.inventory_sha)
    except (ValueError,KeyError,OSError,UnicodeError,MemoryError,TimeoutError) as error:
        result={"status":"CLOSED_PROFILE_READOUT_FAILED_OR_PARTIAL_NO_QUALIFICATION","phase":args.phase,"rank":args.rank,"update":args.update,"error_type":type(error).__name__,"error":str(error),"GPU_clock_calibration_qualified":False,"no_automatic_retry_or_promotion":True}
    result["CPU_resources"]={"affinity":[45],"math_threads":1,"AS_limit_bytes":2*2**30,"seconds":time.monotonic()-began,"peak_RSS_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,"trace_passes":int(args.phase=="trace"),"framework_GPU_tensor_model_archive_calls":0}
    result["refreshed_utc"]=datetime.now(timezone.utc).isoformat();write(output,result);signal.alarm(0);hard.cancel()
    print(json.dumps({"status":result["status"],"output":str(output),"seconds":result["CPU_resources"]["seconds"]}))
    if result["status"].startswith("CLOSED_PROFILE_READOUT_FAILED"):raise SystemExit(1)


if __name__=="__main__":main()
