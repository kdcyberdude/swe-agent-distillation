"""Default-off CPU metadata closure and one-rank streaming complete update6 attribution."""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone, timedelta
from decimal import Decimal
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX="sft31-current-replica32-backward-profile-resume-20261010-trace-reader-"
PREP, AP=(HERE/(PREFIX+name+"-v1.json") for name in ("preparation","admitted-plan"))
INVENTORY=HERE/(PREFIX+"inventory-v1.json")
STREAM=HERE/"sft31-current-raw-resident-complete-profile-resume-20261009-closed-readout-reader-v1.py"
RUNTIME=HERE/"sft31-current-replica-original6-training-resume-20261010-runtime-reader-v2.py"
PROFILE_WORKER=HERE/"sft31-current-replica32-backward-profile-resume-20261010-worker-v2.py"
PRIVATE=("SFT31/replica_attention_complete_backward/","SFT31/replica_QK_softmax_PV_recompute/",
         "SFT31/replica_nested_attention_grad/","SFT31/frozen_BF16_reconstruction/","SFT31/frozen_BF16_input_VJP/")

def require(value,message):
    if not value:raise ValueError(message)
def small(path):
    path=Path(path);require(path.stat().st_size<=8*2**20,"Bounded small metadata/source");return path.read_bytes()
def read(path):return json.loads(small(path))
def pin(path):
    raw=small(path);return dict(path=str(Path(path).resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def stat(path):
    s=Path(path).stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]
def write(path,data):
    raw=json.dumps(data,indent=2,allow_nan=False)+"\n";require(len(raw.encode())<=4*2**20,"Bounded append-only scalar output")
    with Path(path).open("x") as stream:stream.write(raw)
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def admission(path):
    require(Path(path).resolve()==AP,"Exact default-off CPU reader admission")
    prep,plan=read(PREP),read(path)
    require(prep["default_off"] is True and plan["default_off"] is False and plan["dispatch_allowed"] is True,
            "Explicit root CPU cost admission only")
    require(all(plan[k]==value for k,value in prep.items() if k not in ("default_off","dispatch_allowed","actual_binding","root_review","source_sha256")),"Protected CPU scope/bounds/parser")
    root=plan["root_review"];require(pin(root["path"])["sha256"]==root["sha256"],"Root source/cost review pin")
    require(set(plan)==set(prep) and plan["source_sha256"]=={**prep["source_sha256"],str(PREP):pin(PREP)["sha256"],root["path"]:root["sha256"]},"Exact protected CPU source closure plus root review")
    binding=plan["actual_binding"];require(binding is not None and binding["closure_contract"] is not None,"Actual closed metadata contract must be bound")
    require(all(binding["closure_contract"][key]==value for key,value in prep["closure_contract_template"].items()),"Original metadata/initial220/schedule/witness contracts unchanged")
    for name,digest in plan["source_sha256"].items():require(pin(name)["sha256"]==digest,"CPU reader source changed")
    for ref in binding["metadata_dependencies"]:require(pin(ref["path"])==ref,"Exact actual metadata prerequisite")
    return plan

def metadata_source(runtime):
    # Reuse original actual closure up to the tensor/state scan. No arrays or checkpoints are read here.
    source=inspect.getsource(runtime.close)
    # The exact first post-cap statement is pinned from original source and checked by source proof.
    marker="    gates[\"memory_time_artifact_caps\"] = True\n"
    require(source.count(marker)==1,"Original bounded closure metadata cutoff")
    source=source[:source.index(marker)+len(marker)]
    seams=(
        ("result[\"profiled_repetition\"] is None and not result[\"diagnostic_timing\"]","result[\"profiled_repetition\"] == 6 and result[\"diagnostic_timing\"] is True"),
        ("row[\"adapter_grad_norm\"] > 0 and not row[\"profiled\"]","row[\"adapter_grad_norm\"] > 0 and row[\"profiled\"] is (index == 6)"),
        ("for row in rows[\"rows\"])\n", "for index,row in enumerate(rows[\"rows\"]))\n"),
        ("artifact_bytes <= 2 * 2**30","artifact_bytes <= 4 * 2**30"),
    )
    for before,after in seams:
        require(source.count(before)==1,"Exact metadata-only profile seam: "+before);source=source.replace(before,after,1)
    source+="    return {\"source_and_lease_metadata_pass\": True, \"metadata_gates\": gates, \"per_rank\": per_rank, \"actual_metadata\": evidence, \"archive_bytes\": archive_bytes, \"artifact_bytes\": artifact_bytes, \"scope\": \"Metadata/recorded learner counts only; no terminal-array finite or numerical qualification\"}\n"
    ast.parse(source);return source,seams

def inventory(plan):
    binding=plan["actual_binding"];contract=binding["closure_contract"]
    runtime=load(RUNTIME,"frozen_original6_metadata_contract")
    source,_=metadata_source(runtime);scope=dict(vars(runtime));exec(compile(source,str(RUNTIME)+":profile_metadata_only","exec"),scope)
    closure=scope["close"](contract,runtime.Budget(source=plan["metadata_source_byte_cap"]))
    closure["metadata_gates"]={key:(value if value else None) for key,value in closure["metadata_gates"].items()}
    job=Path(contract["job"]);art=job/"worker/candidate";evidence=closure["actual_metadata"];entries=[]
    for rank in range(6):
        cp=art/f"rank{rank}.critical-modules.json";tp=art/f"rank{rank}.trace.json";c=read(cp);boot=read(art/f"rank{rank}.boot.json")
        require(c["rank"]==rank and c["pid"]==boot["pid"] and c["profile_update"]==6 and c["original_methods_restored"]
            and c["executed_source_fork_sha256"]==contract["generated_training_source_sha256"],"Actual source/rank companion join")
        require(all(c[key] is False for key in ("record_shapes","with_stack","profile_memory","FunctionEvent_decoding","key_averages_table","prefetch_policy_modified"))
            and c["new_CUDA_synchronization_calls"]==0 and c["tensor_values_captured"]==c["tensor_references_retained"]==0,"Passive bounded capture policy")
        require(0<tp.stat().st_size<=512*2**20 and c["trace_bytes"]==tp.stat().st_size,"Actual immutable trace bytes")
        entries.append(dict(rank=rank,trace_path=str(tp),trace_stat=stat(tp),companion_pin=pin(cp),clock_anchors=c["clock_anchors"],boot_id=c["boot_id"]))
    return dict(schema="replica32_update6_closed_trace_inventory_v1",closure=closure,entries=entries,
        job=str(job),actual_binding=binding,total_trace_bytes=sum(row["trace_stat"][2] for row in entries),trace_reads=0,
        qualification={key:False for key in ("numerical","pilot","performance","broader_quality","hardware_limit")})

def parser_source(stream):
    source,_=stream.parser_source()
    seams=(
      ("path=ART/f'rank{rank}.update{update}.trace.json'","path=ART/f'rank{rank}.trace.json'"),
      ("parents=sorted(v for v in bythread[tid] if v[2].startswith('SFT31/critical/'))",
       "parents=sorted(v for v in bythread[tid] if v[2].startswith(('SFT31/critical/',*PRIVATE)))"),
      ("cls=launch_scopes[corr].rsplit('/',1)[1];direct_spans[cls].append((x,y))",
       "scope_name=launch_scopes[corr];cls=next((prefix.rstrip('/') for prefix in PRIVATE if scope_name.startswith(prefix)),scope_name.rsplit('/',1)[1]);direct_spans[cls].append((x,y))"),
      ("len(gpu)<=1000000 and len(runtime)<=1000000","len(gpu)<=250000 and len(runtime)<=250000"),
    )
    for before,after in seams:
        require(source.count(before)==1,"Exact current private-scope parser seam");source=source.replace(before,after,1)
    ast.parse(source);return source,seams

def trace_read(plan,rank,inventory_sha):
    require(pin(INVENTORY)["sha256"]==inventory_sha,"Exact frozen metadata inventory")
    inv=read(INVENTORY);require(inv["actual_binding"]==plan["actual_binding"] and inv["closure"]["source_and_lease_metadata_pass"],"Actual closed cohort bound")
    item=next(row for row in inv["entries"] if row["rank"]==rank);job=Path(inv["job"]);art=job/"worker/candidate"
    for path,expected in inv["closure"]["actual_metadata"].items():require(pin(path)==expected,"Closed metadata immutable since inventory")
    require(pin(item["companion_pin"]["path"])==item["companion_pin"] and stat(item["trace_path"])==item["trace_stat"],"Exact one closed trace")
    stream=load(STREAM,"frozen_bounded_C_trace_stream");source,_=parser_source(stream)
    scope={"__file__":str(stream.OLD),"__name__":"current_replica32_interval_reader","PRIVATE":PRIVATE}
    exec(compile(source,str(STREAM)+":exact_current_cohort_seams","exec"),scope)
    scope.update(ART=art,Trace=stream.Trace)
    row=scope["recover"](rank,6)
    require(stat(item["trace_path"])==item["trace_stat"],"Trace immutable through one fresh hash/parser pass")
    companion=read(item["companion_pin"]["path"]);labels=row.pop("source_labels")
    require(len(labels)==len(companion["module_calls"])<=16384,"Complete retained scalar call-label coverage")
    for call in companion["module_calls"]:
        require(labels[call["ordinal"]]==dict(label=call["label"],phase=call["source_phase"],module_name=call["module_name"],module_class=call["module_class"]),"Exact ordinal/source/phase join")
    a,b=(row["complete_update"][key] for key in ("start_trace_us","end_trace_us"))
    required=("SFT/forward","SFT/backward","SFT31/gradient_validation_clip","SFT31/norm_all_reduce","SFT/optimizer","SFT31/final_sync")
    row["phase_coverage"]={"missing":[key for key in required if key not in row["source_group_metrics"]],
        "outside_complete_update":[entry[2] for entry in row["source_phase_annotations"] if not a<=entry[0]<=entry[1]<=b]}
    row["clock_join"]={"CPU_anchors":item["clock_anchors"],"boot_id":item["boot_id"],"trace_baseTimeNanoseconds":row["trace_header"].get("baseTimeNanoseconds"),"crossrank_GPU_clock_calibration":"unknown"}
    base=row["clock_join"]["trace_baseTimeNanoseconds"]
    if type(base) is int:
        bounds=[base+int(Decimal(str(value))*1000) for value in (a,b)]
        before,after=(item["clock_anchors"][key]["realtime_ns"] for key in ("before_profile","after_profile"))
        row["clock_join"].update(CPU_complete_update_ns=bounds,within_capture_bracket=before<=bounds[0]<=bounds[1]<=after,
            CPU_complete_update_IST=[datetime.fromtimestamp(value/1e9,timezone(timedelta(hours=5,minutes=30))).isoformat() for value in bounds])
    row.update(schema="replica32_update6_onepass_trace_result_v1",status="DIAGNOSTIC_CURRENT_SOURCE_CORRELATED_INTERVALS_ONLY",inventory_sha256=inventory_sha,
        companion_pin=item["companion_pin"],logical_trace_payload_bytes=row["trace"]["bytes"],full_onepass_trace_sha256=row["trace"]["sha256"],
        source_phase_and_private_scopes="Same-rank intervals; private attention recompute/nested-grad, frozen BF16 decode/input-VJP, native/FSDP scopes. All sums can overlap.",
        adapter_backward_ownership="unknown unless real autograd sequence/launch joins establish it; unclassified GEMMs are not declared adapter or removable cost",
        wire_bandwidth="unknown",qualification={key:False for key in ("numerical","pilot","performance","broader_quality","hardware_limit")},
        limits=["Profiler timings differ from production; no speedup, quality or hardware-limit promotion.","Interval unions/intersections are measured concurrency, not counterfactual removable time.","NCCL kernels can include waits; copies' declared bytes do not measure PCIe/riser or DRAM wire traffic.","Unique runtime correlation plus same-thread source containment only; indirect/autograd ownership and ambiguous correlations remain unknown.","CPU anchors/baseTime support host clock joins; no calibrated distributed GPU critical path.","Terminal/state tensors are never read; recorded Adam6/initial220/finite summaries are metadata scope."])
    return row

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--run",action="store_true");parser.add_argument("--plan",type=Path)
    parser.add_argument("--stage",choices=("inventory","rank"));parser.add_argument("--rank",type=int);parser.add_argument("--inventory-sha")
    args=parser.parse_args()
    if not args.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(args.plan==AP,"Exact CPU-only AP");resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(90)
    plan=admission(args.plan);started=time.monotonic()
    if args.stage=="inventory":path=INVENTORY;result=inventory(plan)
    else:
        require(args.rank in range(6) and args.inventory_sha,"One admitted rank at a time")
        path=HERE/(PREFIX+f"rank{args.rank}-result-v1.json");result=trace_read(plan,args.rank,args.inventory_sha)
    result["CPU_seconds"]=time.monotonic()-started;write(path,result)
if __name__=="__main__":main()
