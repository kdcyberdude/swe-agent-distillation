"""Default-off small-JSON aggregate of raw-owner complete-update diagnostics."""
import argparse
from datetime import datetime,timezone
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
BASE="sft31-current-raw-resident-complete-profile-resume-20261009-"
PREFIX=BASE+"closed-aggregate-"
PREP=HERE/(PREFIX+"preparation-v1.json")
AP=HERE/(PREFIX+"admitted-plan-v1.json")
INVENTORY=HERE/(BASE+"closed-readout-inventory-v1.json")
CPU_AP=HERE/(BASE+"closed-readout-admitted-plan-v1.json")
CPU_READER=HERE/(BASE+"closed-readout-reader-v1.py")
CPU_AP_SHA="ee0fa521e6eafccfb6a0738b23841e620fa39bcce8409bdf7f75348bd1060ea7"
INVENTORY_SHA="63cc317326ff93f06447ea3cc9e9a4c4a39ac2cc1cc05fdebf4c473ed20ee13f"
CPU_READER_SHA="15a7fddbb7f31ec08f914282af5fa74d8eefa027bcb5c9a5fc53cfcd32ee1b04"
PHASES=("SFT/forward","SFT/backward","SFT31/gradient_validation_clip","SFT31/norm_all_reduce","SFT/optimizer","SFT31/final_sync")
SANITY_ROUNDING_SECONDS=1e-6


def require(value,message):
    if not value:raise ValueError(message)


def read_pin(path):
    path=Path(path);before=path.stat();require(before.st_size<=4*2**20,"Small JSON/source cap")
    payload=path.read_bytes();after=path.stat()
    require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),"Immutable completed small input")
    p={"path":str(path.resolve()),"bytes":len(payload),"sha256":hashlib.sha256(payload).hexdigest()}
    return json.loads(payload),p


def pin(path):
    path=Path(path);require(path.stat().st_size<=4*2**20,"Small source cap")
    payload=path.read_bytes();return {"path":str(path.resolve()),"bytes":len(payload),"sha256":hashlib.sha256(payload).hexdigest()}


def admission(path):
    require(path==AP,"Exact aggregate CPU AP")
    prep,_=read_pin(PREP);plan,_=read_pin(AP);review=plan["root_source_admission"]
    require(prep["default_off"] is True and prep["dispatch_allowed"] is False and plan["default_off"] is False and plan["dispatch_allowed"] is True and set(plan)==set(prep)|{"root_source_admission"},"Explicit root CPU cost admission")
    require(all(plan[k]==v for k,v in prep.items() if k not in ("default_off","dispatch_allowed","source_sha256")),"Protected source/cost/readout scope")
    require(pin(review["path"])["sha256"]==review["sha256"],"Pinned root source review")
    require(plan["source_sha256"]=={**prep["source_sha256"],str(PREP):pin(PREP)["sha256"],review["path"]:review["sha256"]},"Exact aggregate source closure")
    for source,digest in plan["source_sha256"].items():require(pin(source)["sha256"]==digest,"Frozen aggregate source changed")
    return plan


def compact_row(row,item):
    require(row["status"]=="ACTUAL_COMPLETE_PROFILE_TRACE_SOURCE_JOINED_GPU_CLOCK_UNQUALIFIED" and (row["rank"],row["update"])==(item["rank"],item["update"]),"Actual successful selected rank/update result")
    require(row["inventory_sha256"]==INVENTORY_SHA and row["companion_pin"]==item["companion_pin"] and row["trace"]["path"]==item["trace_path"] and row["trace"]["bytes"]==item["trace_stat"][2] and len(row["trace"]["sha256"])==64,"Same inventory/companion/one-pass trace evidence")
    require(row["source_label_count"]==item["source_call_count"],"Complete trace/companion source-call count")
    coverage=row["complete_phase_annotation_coverage"]
    require(coverage["required"]==list(PHASES),"Original complete-update required phases")
    phase_complete=coverage["all_present"] is True and coverage["all_inside"] is True and not coverage["missing"] and not coverage["outside_complete_update"]
    clock=row["clock_join"]
    require(clock["GPU_clock_calibration_qualified"] is False and clock["crossrank_GPU_ordering_qualified"] is False,"No inherited GPU clock or ordering qualification")
    total=row["complete_update"]["seconds"]
    measured={k:row[k] for k in ("GPU_compute_union_seconds","GPU_NCCL_union_seconds","GPU_copy_memset_union_seconds","GPU_busy_union_seconds","GPU_idle_union_seconds")}
    require(math.isfinite(total) and total>0 and all(math.isfinite(v) and -SANITY_ROUNDING_SECONDS<=v<=total+SANITY_ROUNDING_SECONDS for v in measured.values()),"Finite bounded same-rank trace unions")
    require(math.isclose(measured["GPU_busy_union_seconds"]+measured["GPU_idle_union_seconds"],total,rel_tol=1e-9,abs_tol=SANITY_ROUNDING_SECONDS),"Busy and idle partition original complete interval")
    phases=[]
    for name in PHASES:
        group=row["source_group_metrics"].get(name)
        phases.append({"phase":name,"CPU_wall_union_seconds":None if group is None else group["CPU_union_seconds"],"GPU_compute_intersection_union_seconds":None if group is None else group["GPU_compute_overlap_seconds"],"GPU_NCCL_intersection_union_seconds":None if group is None else group["NCCL_overlap_seconds"],"GPU_copy_intersection_union_seconds":None,"copy_scope":"unknown: upstream reader did not retain phase-copy intersections","no_tracked_GPU_overlap_union_seconds":None if group is None else group["GPU_idle_overlap_seconds"],"annotation_count":0 if group is None else group["count"]})
    source=[]
    for name,group in row["source_group_metrics"].items():
        if name in PHASES or name=="SFT31/complete_update":continue
        direct=row["direct_launch_source_metrics"].get(name,{})
        source.append({"source_class_or_annotation":name,"CPU_union_seconds":group["CPU_union_seconds"],"no_tracked_GPU_overlap_union_seconds":group["GPU_idle_overlap_seconds"],"GPU_compute_intersection_union_seconds":group["GPU_compute_overlap_seconds"],"GPU_NCCL_intersection_union_seconds":group["NCCL_overlap_seconds"],"directly_correlated_GPU_union_seconds":direct.get("GPU_union_seconds"),"directly_correlated_GPU_event_count":direct.get("GPU_event_count"),"calls":group["count"]})
    source.sort(key=lambda v:(v["directly_correlated_GPU_union_seconds"] or 0,v["no_tracked_GPU_overlap_union_seconds"]),reverse=True)
    phase_gaps=sorted((v for v in phases if v["no_tracked_GPU_overlap_union_seconds"] is not None),key=lambda v:v["no_tracked_GPU_overlap_union_seconds"],reverse=True)
    direct=row["correlation_counts"];unknown=row["correlation_unknown_counts"]
    signatures=row.get("actual_shape_precision_signatures",[])
    selected=sorted((v for v in signatures if v["signature"]["class"] in ("native._native_forward","native._native_prepared","Linear","original.decode_weight","Gemma4TextAttention")),key=lambda v:v["calls"],reverse=True)[:24]
    actual=row.get("actual_update_row")
    require(actual==item.get("actual_update_row") and actual is not None and actual["repetition"]==item["update"] and actual["profiled"] is True,"Actual original update scalar row")
    return {"rank":row["rank"],"update":row["update"],"complete_update_trace_seconds":total,**measured,"phases":phases,"phase_coverage_complete":phase_complete,"phase_coverage":coverage,"largest_same_rank_observed_phase_gaps":phase_gaps[:3],"top_source_observations":source[:20],"direct_launch_source_metrics":row["direct_launch_source_metrics"],"correlation_counts":direct,"correlation_unknown_counts":unknown,"duplicate_runtime_correlations":row["duplicate_runtime_correlations"],"top_executed_kernel_event_duration_sums_seconds":row["top_executed_kernel_sums_seconds"][:12],"selected_actual_shape_precision_signatures":selected,"shape_signature_scope":"Top24 annotated source signatures by logical calls; not executed operation counts or kernel FLOP counts.","native_storage_ledger":row["native_source_minimum_storage_ledger"],"decoder_shape_gap":row["decoder_shape_gap"],"hardware_point_samples":row["hardware_point_samples"],"thermal_flag_scope":"Raw throttle_reasons mask preserved without interpretation; point samples do not establish thermal throttling.","CPU_clock_join":clock,"actual_work_scope":{k:actual[k] for k in ("input_tokens","target_tokens","useful_model_training_flops_estimate","batch_index","batch_sha256")},"profiled_update_board_energy":actual["energy"],"original_update_peak_allocated_bytes":actual["peak_allocated_bytes"],"original_update_peak_reserved_bytes":actual["peak_reserved_bytes"],"trace_evidence":row["trace"],"GPU_clock_calibration_qualified":False}


def decisions(rows):
    focus=[r for r in rows if r["rank"]==2]
    if not focus:focus=rows
    suggestions=[]
    gaps=[(p["no_tracked_GPU_overlap_union_seconds"],r,p) for r in focus for p in r["phases"] if p["phase"]=="SFT/backward" and p["no_tracked_GPU_overlap_union_seconds"] is not None]
    if gaps:
        seconds,r,p=max(gaps,key=lambda v:v[0])
        suggestions.append({"priority":1,"evidence":"Observed same-rank backward gap; rank2 focus requested","rank":r["rank"],"update":r["update"],"phase":p["phase"],"no_tracked_GPU_overlap_union_seconds":seconds,"complete_update_seconds":r["complete_update_trace_seconds"],"next_decision":"Attribute the observed backward gaps to original host waits, activation offload/restores, native BF16 VJP and launch dependencies using retained source plus a bounded local operation/counter screen. Avoid another full trace until a specific missing causal join requires it.","gain_or_removed_delay":"unknown; overlap does not prove removable delay or a distributed critical path"})
    copies=[(r["GPU_copy_memset_union_seconds"],r) for r in focus]
    if copies:
        seconds,r=max(copies,key=lambda v:v[0]);suggestions.append({"evidence":"Observed complete-update copies","rank":r["rank"],"update":r["update"],"GPU_copy_memset_union_seconds":seconds,"next_decision":"Separate pageable activation copies from native preparation and collective traffic using original source and a bounded operation/lifetime screen. Phase-copy intersections, DRAM transactions and PCIe wire rates remain unknown.","gain_or_removed_delay":"unknown; copy union does not establish bandwidth saturation"})
    for cls,title in (("native._native_forward","Original native forward"),("native._native_prepared","Raw-resident native preparation"),("Gemma4TextAttention","Attention"),("original.decode_weight","Original BF16 decoder")):
        available=[(r["direct_launch_source_metrics"].get(cls,{}).get("GPU_union_seconds",0),r) for r in focus]
        if not available:continue
        seconds,r=max(available,key=lambda v:v[0])
        if seconds<=0:continue
        decisions_by_class={"native._native_forward":"Bind dominant actual Marlin launch geometry to actual annotated source shapes, then prepare one shape-specific arithmetic-preserving launch/reuse screen under the observed memory envelope.","native._native_prepared":"Inspect actual resident-raw cat/transpose/repack/permutation and current prepared-cache lifetime; remove only demonstrated repeated layout/preparation work, preserving exact prepared bytes and original forward.","Gemma4TextAttention":"Inspect actual executed attention kernel names/precision and original attention contract. Any BF16 or kernel arithmetic change needs retained represented-input forward/backward reference gates before a training screen.","original.decode_weight":"Decoder union is measured here, but percall stem/NK is missing. Join exact geometry before selecting a decode/VJP fusion; preserve BF16 rounding and original incoming.matmul(W)."}
        suggestions.append({"evidence":title,"source_class":cls,"rank":r["rank"],"update":r["update"],"observed_direct_GPU_union_seconds":seconds,"GPU_event_count":r["direct_launch_source_metrics"][cls]["GPU_event_count"],"next_decision":decisions_by_class[cls],"priority_rule":"Prioritize actual useful same-rank work and source dependency evidence, not NCCL residence sums.","gain_or_removed_delay":"unknown; correlated union is not removable critical time"})
    return suggestions


def aggregate(phase,plan):
    inv,invpin=read_pin(INVENTORY);require(invpin["sha256"]==INVENTORY_SHA,"Exact actual closed inventory")
    upstream,uppin=read_pin(CPU_AP);require(uppin["sha256"]==CPU_AP_SHA and upstream["source_sha256"][str(CPU_READER)]==CPU_READER_SHA and upstream["default_off"] is False and upstream["dispatch_allowed"] is True,"Actual admitted pinned streaming reader")
    require(inv["status"]=="CLOSED_PROFILE_METADATA_JOINED_TRACE_COVERAGE_PENDING" and inv["operation_completed"] is True and inv["source_and_lease_metadata_join"] is True and inv["original_two_update_scope_join"] is True and inv["all12_trace_companions_present"] is True,"Actual completed source/lease/original scope inventory")
    require(inv["GPU_clock_calibration_qualified"] is False and inv["original_two_update_scope"]=={"input_tokens":18793,"target_tokens":849,"useful_model_training_flops_estimate":2304212030357504},"Fixed original useful work and unqualified GPU clock")
    require(len(inv["entries"])==12 and {(x["rank"],x["update"]) for x in inv["entries"]}=={(r,u) for r in range(6) for u in (1,2)},"Exactly12 actual capture entries")
    expected={p["path"]:p for p in plan["closed_input_pins"]}
    require(expected[str(INVENTORY)]==invpin and expected[str(CPU_AP)]==uppin,"Frozen actual inventory/CPU admission data pins")
    executions={}
    for group in plan["actual_trace_executions"]:
        rec,recpin=read_pin(group["receipt"]["path"]);launch,launchpin=read_pin(group["launch"]["path"])
        require(recpin==group["receipt"] and launchpin==group["launch"] and rec["exit_code"]==0 and rec["timed_out"] is False and rec["reader"]==launch["reader"]=={ "path":str(CPU_READER),"sha256":CPU_READER_SHA} and rec["admission"]==launch["admission"]=={"path":str(CPU_AP),"sha256":CPU_AP_SHA} and rec["inventory"]==launch["inventory"]=={"path":str(INVENTORY),"sha256":INVENTORY_SHA} and rec["command"]==launch["command"] and rec["CPU"]==[45] and rec["math_threads"]==1 and rec["CUDA_VISIBLE_DEVICES"]=="","Actual completed one-pass source-bound CPU execution")
        executions[group["result_path"]]=rec
    rows=[];inputs=[invpin,uppin];pending=[];failures=[]
    for item in sorted(inv["entries"],key=lambda v:(v["rank"],v["update"])):
        path=HERE/(BASE+f"closed-readout-rank{item['rank']}-update{item['update']}-result-v1.json")
        if not path.exists():pending.append({"rank":item["rank"],"update":item["update"],"path":str(path)});continue
        try:
            row,p=read_pin(path);inputs.append(p);require(expected[str(path)]==p and executions[str(path)]["result"]=={"path":str(path),"sha256":p["sha256"]},"Actual CPU receipt/result/frozen pin join");require(row["CPU_resources"]["trace_passes"]==1 and row["CPU_resources"]["framework_GPU_tensor_model_archive_calls"]==0,"One-pass CPU-only actual trace readout")
            rows.append(compact_row(row,item))
        except (ValueError,KeyError,OSError,json.JSONDecodeError) as error:failures.append({"rank":item["rank"],"update":item["update"],"path":str(path),"error_type":type(error).__name__,"error":str(error)})
    all_present=len(rows)==12 and not pending and not failures
    all_phases=all_present and all(r["phase_coverage_complete"] for r in rows)
    actual_scope={k:sum(r["actual_work_scope"][k] for r in rows) for k in ("input_tokens","target_tokens","useful_model_training_flops_estimate")}
    scope_exact=all_present and actual_scope==inv["original_two_update_scope"]
    if all_present:require(scope_exact,"All12 actual rank useful work equals original two-update scope")
    status="ACTUAL_ALL12_RAW_COMPLETE_UPDATE_PROFILE_SOURCE_COVERAGE_DIAGNOSTIC_JOINED" if all_phases and scope_exact else "ACTUAL_PARTIAL_RAW_COMPLETE_UPDATE_PROFILE_DIAGNOSTIC_HELD"
    return {"schema":"raw_complete_profile_small_result_aggregate_v1","status":status,"phase":phase,"all12_successful_results":all_present,"all12_complete_CPU_phase_coverage":all_phases,"original_allrank_two_update_scope_exact":scope_exact,"actual_available_work_scope":actual_scope,"expected_allrank_two_update_scope":inv["original_two_update_scope"],"source_and_lease_inventory_scope":True,"input_evidence":inputs,"actual_trace_execution_evidence":plan["actual_trace_executions"],"pending":pending,"failures":failures,"ranks_updates":rows,"next_bounded_decisions_from_actual_rows":decisions(rows),"GPU_clock_calibration_qualified":False,"crossrank_GPU_ordering_or_critical_path_qualified":False,"DRAM_utilization":"unknown: no physical transaction/utilization counters","PCIe_wire_or_riser_utilization":"unknown: no physical wire/rootcut measurement","phase_copy_intersections":"unknown: absent in upstream small results; whole-update copy union is observed","decoder_percall_exact_NK_bytes_FLOPs":"unknown: stem absent from source observer","numerical_qualified":False,"pilot_training_quality_qualified":False,"broader_quality_qualified":False,"unprofiled_performance_or_hardware_limit_qualified":False,"limits":["Each row is a same-rank observed trace-domain union/intersection. Overlapping phases and ranks are not additive, and no counterfactual gain or removable delay is inferred.","CPU anchors/baseTime support observed host placement, while per-device/crossrank GPU calibration remains unknown. Missing launches, dropped-event counts and indirect/autograd ownership remain explicit unknown.","Native source storage ledgers are represented-group lower bounds, not executed operation counts, DRAM transactions or PCIe wire bytes. Decoder exact percall dimensions remain unknown.","Before/after thermal/power/allocator point samples and profiled board energy do not establish sustainable twohour operation. Diagnostic profiler rates do not promote current qualified performance or equivalent quality."]}


def main():
    cli=argparse.ArgumentParser();cli.add_argument("--run",action="store_true");cli.add_argument("--plan",type=Path);cli.add_argument("--phase",choices=("preview","complete"));args=cli.parse_args()
    if not args.run:print('{"default_off":true,"GPU_framework_calls":0,"raw_trace_reads":0}');return
    began=time.monotonic();hard=threading.Timer(90,lambda:os._exit(124));hard.daemon=True;hard.start()
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError("CPU85s")));signal.alarm(85)
    require(sorted(os.sched_getaffinity(0))==[42] and not os.environ.get("CUDA_VISIBLE_DEVICES") and all(os.environ.get(k)=="1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")),"CPU42/math1/noCUDA")
    plan=admission(args.plan);require(args.phase,"Explicit preview or complete small aggregate")
    output=HERE/(PREFIX+args.phase+"-result-v1.json");require(not output.exists(),"Append-only aggregate output")
    result=aggregate(args.phase,plan)
    result["refreshed_utc"]=datetime.now(timezone.utc).isoformat();result["CPU_resources"]={"affinity":[42],"math_threads":1,"AS_limit_bytes":512*2**20,"seconds":time.monotonic()-began,"peak_RSS_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,"raw_trace_reads":0,"framework_GPU_tensor_payload_calls":0}
    payload=json.dumps(result,indent=2,allow_nan=False)+"\n";require(len(payload.encode())<=4*2**20,"Compact4MiB aggregate cap")
    with output.open("x") as stream:stream.write(payload)
    signal.alarm(0);hard.cancel();print(json.dumps({"status":result["status"],"rows":len(result["ranks_updates"]),"output":str(output)}))
    if args.phase=="complete" and not result["all12_complete_CPU_phase_coverage"]:raise SystemExit(1)


if __name__=="__main__":main()
