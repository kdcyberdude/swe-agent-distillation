"""Default-off one-pass rank2 profile attribution; no training or tensor reads."""
import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from decimal import Decimal
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX="sft31-current-attention-centered-BF16-training-resume-20261010-"
OLD=HERE/"sft31-current-sharded-MLP-replay-resume-20261010-profile-trace-reader-v3.py"
OLD_SHA="a48ba6441479d523987ebb8a57bac2248762510a892ed72ed11c99d49f1fcffa"
JOB_LABEL="sft31_current_centered_BF16_attention_original6_profile_rank2_resume_20261010_v1"
EXPECTED_BODY="6a08d29ca18a8a1791dcdc52460011a45ca0ab583e97179a8d6f6de063d736d5"
PHASES=("SFT/forward","SFT/backward","SFT31/gradient_validation_clip","SFT31/norm_all_reduce","SFT/optimizer","SFT31/final_sync")
PRIVATE=("SFT31/manual_centered/forward/","SFT31/manual_centered/backward/",
 "SFT31/frozen_BF16_input_VJP/","SFT31/frozen_BF16_reconstruction/","SFT31/layer_protocol/",
 "SFT31/diagnostic_gradient_hash_CPU_readback","SFT31/diagnostic_saved_gradient_CPU_copy","SFT31/clip_norm_scalar_readback")
FILL_CPU_NAMES=("aten::empty","aten::empty_like","aten::empty_strided","aten::empty.memory_format",
 "aten::fill_","aten::zero_","aten::zeros","aten::zeros_like")
COST=dict(CPU=46,math_threads=1,RAM_bytes=4*2**30,wall_seconds=300,
 trace_bytes=2**30,metadata_source_bytes=32*2**20,companion_bytes=8*2**20,report_bytes=8*2**20,
 GPU_events=1000000,runtime_events=1000000,annotations=1250000,raw_events=10000000,
 labels=16384,process_thread_metadata=65536,distinct_kernel_names=10000,max_enclosing_parents=64)


def require(ok,message):
    if not ok:raise ValueError(message)


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


require(hashlib.sha256(OLD.read_bytes()).hexdigest()==OLD_SHA,"Frozen arbitrary-integer parser provider")
old=load(OLD,"frozen_MLP_streaming_attribution")
file_stat,Metadata=old.file_stat,old.Metadata
TraceProgress={"logical_raw_bytes":0,"passes_started":0,"completed":False}


def parser_source(stream):
    original,_=old.parser_source(stream)
    seams=(
      ("path.stat().st_size<=256*2**20","path.stat().st_size<=COST['trace_bytes']"),
      ("raw_count<=5000000","raw_count<=COST['raw_events']"),
      ("metadata.append(e)","metadata.append(e);require(len(metadata)<=COST['process_thread_metadata'],'Bounded process/thread metadata')"),
      ("cat not in ('user_annotation','kernel','gpu_memcpy','gpu_memset','cuda_runtime','cuda_driver')",
       "cat not in ('user_annotation','kernel','gpu_memcpy','gpu_memset','cuda_runtime','cuda_driver','cpu_op')"),
      ("name=e['name'];args=e.get('args',{})","name=e['name'];args=e.get('args',{})\n        if cat=='cpu_op' and name not in FILL_CPU_NAMES:continue"),
      ("if cat=='user_annotation':","if cat=='user_annotation' or cat=='cpu_op':"),
      ("require(len(annotations)<=100000,'Bounded annotation events at insertion')","require(len(annotations)<=COST['annotations'],'Bounded annotation events at insertion')"),
      ("len(runtime_all)<=500000","len(runtime_all)<=COST['runtime_events']"),
      ("len(gpu)<=500000 and len(runtime)<=500000 and len(annotations)<=100000","len(gpu)<=COST['GPU_events'] and len(runtime)<=COST['runtime_events'] and len(annotations)<=COST['annotations']"),
      ("ordinal=int(match[4]);require(ordinal not in labels","ordinal=int(match[4]);require(len(labels)<COST['labels'],'Bounded scalar labels');require(ordinal not in labels"),
      ("if corr in runtime:runtime[corr]=None;runtime_duplicates+=1","require(corr in runtime or len(runtime)<COST['runtime_events'],'Bounded runtime correlations at insertion')\n                if corr in runtime:runtime[corr]=None;runtime_duplicates+=1"),
      ("if candidates:\n                launch_ancestors", "require(len(candidates)<=COST['max_enclosing_parents'],'Bounded launch ancestors')\n            if candidates:\n                launch_ancestors"),
      ("kernel_names[name]+=max(0,min(b,y)-max(a,x))/1e6","require(name in kernel_names or len(kernel_names)<COST['distinct_kernel_names'],'Bounded distinct kernel names')\n        kernel_names[name]+=max(0,min(b,y)-max(a,x))/1e6"))
    source=original
    for before,after in seams:
        require(source.count(before)==1,"Unique bounded-parser seam: "+before);source=source.replace(before,after,1)
    inverse=source
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    require(inverse==original,"Exact retained parser inverse")
    ast.parse(source);return source,seams


def checked_trace(stream,expected_stat):
    source=ast.get_source_segment(OLD.read_text(),next(n for n in ast.parse(OLD.read_text()).body
      if isinstance(n,ast.FunctionDef) and n.name=="checked_trace"))
    before="read_bytes<=256*2**20";after="read_bytes<=COST['trace_bytes']"
    require(source.count(before)==1,"One streaming byte-cap seam");source=source.replace(before,after,1)
    # Exact C iterator function retains use_float=False and ts/dur boundary conversion.
    marker="digest.update(block);read_bytes+=len(block)\\n                        require(read_bytes<=COST"
    replacement="digest.update(block);read_bytes+=len(block);TraceProgress['logical_raw_bytes']=read_bytes\\n                        require(read_bytes<=COST"
    require(source.count(marker)==1,"One actual read progress seam");source=source.replace(marker,replacement,1)
    before='"Decimal":Decimal}';after='"Decimal":Decimal,"COST":COST,"TraceProgress":TraceProgress}'
    require(source.count(before)==1,"Actual generated Trace globals");source=source.replace(before,after,1)
    namespace={**vars(old),**globals()};exec(compile(source,str(__file__)+":checked_C_iterator","exec"),namespace)
    cls=namespace["checked_trace"](stream,expected_stat)
    return cls


def scope_group(name):
    if name in FILL_CPU_NAMES:return name
    if name.startswith("SFT31/layer_protocol/"):return "/".join(name.split("/")[:3])
    for prefix in PRIVATE:
        if name.startswith(prefix):return prefix.rstrip("/")
    if name.startswith("SFT31/critical/") and name.endswith("/FSDPParamGroup"):
        return "FSDP/"+name.rsplit("/",2)[1]
    return name if name in PHASES else None


def classify(row,functions):
    node=next(n for n in ast.parse(OLD.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="classify")
    namespace={**vars(old),**globals()}
    exec(compile(ast.get_source_segment(OLD.read_text(),node),str(__file__)+":retained_union_classify","exec"),namespace)
    return namespace["classify"](row,functions)


def fill_metrics(row,details,functions):
    """Names prove dtype only when explicit. Enclosing CPU labels expose allocation/zero roles."""
    merged,length=functions["merged"],functions["length"]
    a,b=row["complete_update"]["start_trace_us"],row["complete_update"]["end_trace_us"]
    def clip(spans):return [(max(a,x),min(b,y)) for x,y in spans if max(a,x)<min(b,y)]
    parents=defaultdict(list);launches=defaultdict(list)
    for x,y,name,tid in details["annotations"]:
        if scope_group(name) is not None:parents[tid].append((x,y,name))
    for corr,r in details["runtime"].items():
        if r is not None:launches[r[3]].append((r[0],r[1],corr))
    ancestry={}
    for tid,items in launches.items():
        ordered=sorted(parents[tid]);cursor=0;active=[]
        for x,y,corr in sorted(items):
            while cursor<len(ordered) and ordered[cursor][0]<=x:active.append(ordered[cursor]);cursor+=1
            active=[v for v in active if v[1]>=x]
            candidates=[v[2] for v in active if v[1]>=y]
            require(len(candidates)<=COST["max_enclosing_parents"],"Bounded fill source ancestors")
            ancestry[corr]=candidates
    spans=defaultdict(list);counts=Counter();sums=Counter();source_spans=defaultdict(list);source_counts=Counter()
    for x,y,name,kind,corr,*_ in details["gpu"]:
        current=clip([(x,y)])
        if not current:continue
        if kind=="copy_memset" and "memset" in name.lower():category="GPU_memset_value_unknown"
        elif "FillFunctor<float>" in name:
            names=ancestry.get(corr,())
            if any(n in ("aten::zero_","aten::zeros","aten::zeros_like") for n in names):category="float_fill_inside_explicit_zero_CPU_op"
            elif any(n.startswith("aten::empty") for n in names):category="float_fill_inside_empty_allocation_CPU_op"
            elif "aten::fill_" in names:category="float_fill_inside_fill_CPU_op_value_unknown"
            else:category="float_fill_CPU_role_unknown"
        elif "FillFunctor<" in name:category="other_dtype_fill_kernel"
        else:continue
        counts[category]+=1;spans[category].extend(current);sums[category]+=sum(y-x for x,y in current)/1e6
        for n in ancestry.get(corr,()):
            group=scope_group(n)
            if group is not None and group.startswith("SFT31/manual_centered/"):
                key=category+"/"+group;source_spans[key].extend(current);source_counts[key]+=1
    return dict(categories={k:dict(launches=counts[k],GPU_union_seconds=length(v),GPU_event_duration_sum_seconds=sums[k]) for k,v in sorted(spans.items())},
      all_named_fill_union_seconds=length([s for k,v in spans.items() if "fill" in k for s in v]),
      manual_phase_source_ancestors={k:dict(launches=source_counts[k],GPU_union_seconds=length(v)) for k,v in sorted(source_spans.items())},
      interpretation="Explicit FillFunctor<float> proves namedFP32 fill kernels only. Empty/zero/fill CPU ancestry requires a unique same-thread runtime correlation. Scalar fill values, NaN-poison cause and removable cost are unknown. Non-fill output-write kernels are not classified as fills; memset value is unknown. Nested unions/streams overlap and cannotbeadded.")


def read_actual(review,metadata):
    require(review["root_authorized_after_C0"] and review["source_review_passed"] and review["cost"]==COST,"Explicit reviewed one-pass CPU cost")
    binding=review["actual_binding"];job=ROOT/"benchmarks/results/training_perf/gpu_queue/jobs"/JOB_LABEL;art=job/"worker/candidate"
    runtime,_=metadata.get(binding["runtime_closure"]["path"],binding["runtime_closure"])
    mf,_=metadata.get(binding["MF"]["path"],binding["MF"])
    outer,_=metadata.get(binding["C0"]["path"],binding["C0"])
    require(runtime["runtime_metadata_closure_passed"] and runtime["source_archive_closure"]["passed"]
      and runtime["source_archive_closure"]["current_and_archived_sources_closed"]
      and runtime["source_archive_closure"]["job_label"]==JOB_LABEL==mf["label"]
      and runtime["source_archive_closure"]["MF"]==binding["MF"] and outer["exit_code"]==0
      and not outer["timed_out"] and outer["gpus"]==list(range(6)) and binding["C0"]["path"]==str(job/"receipt.json"),"Actual closed six-rank source/learnerC0")
    companion,cp=metadata.get(binding["companion"]["path"],binding["companion"])
    boot,_=metadata.get(binding["boot"]["path"],binding["boot"])
    trace=runtime["rank2_profile_observer"]["trace"]
    expected_stat=[trace[k] for k in ("dev","ino","size","mtime_ns")]
    require(cp==runtime["actual_metadata"][str(art/"rank2.critical-modules.json")]
      and companion["pid"]==boot["pid"]==runtime["rank2_profile_observer"]["pid"]
      and companion["boot_id"]==runtime["rank2_profile_observer"]["boot_id"]
      and companion["executed_source_fork_sha256"]==EXPECTED_BODY
      and trace["path"]==str(art/"rank2.trace.json") and 0<trace["size"]<=COST["trace_bytes"]
      and file_stat(trace["path"])==expected_stat,"Pinned actual companion/host/source/trace stat; no upfront trace hash")
    require(binding["trace_SHA256"] is None,"First raw pass has explicitly unknown prior SHA")
    stream=old.load(old.STREAM,"pinned_existing_C_stream")
    source,_=parser_source(stream);namespace={"__file__":str(stream.OLD),"__name__":"bounded_centered_rank2_recover",
      "PRIVATE":PRIVATE,"FILL_CPU_NAMES":FILL_CPU_NAMES,"COST":COST}
    exec(compile(source,str(__file__)+":bounded_recover","exec"),namespace)
    namespace.update(ART=art,Trace=checked_trace(stream,expected_stat),read=lambda path:metadata.get(path)[0])
    TraceProgress["passes_started"]+=1;require(TraceProgress["passes_started"]==1,"One trace pass only")
    row=namespace["recover"](2,1);TraceProgress["completed"]=True
    require(row["trace"]["bytes"]==trace["size"] and file_stat(trace["path"])==expected_stat,"Fresh single-pass digest/stat")
    labels=row.pop("source_labels")
    require(len(labels)==len(companion["module_calls"]),"All scalar labels present")
    for call in companion["module_calls"]:
        require(labels[call["ordinal"]]==dict(label=call["label"],phase=call["source_phase"],module_name=call["module_name"],module_class=call["module_class"]),"Exact ordinal source companionjoin")
    d=row["_details"];row["fill_kernel_diagnostics"]=fill_metrics(row,d,namespace)
    row=classify(row,namespace)
    a,b=(row["complete_update"][k] for k in ("start_trace_us","end_trace_us"))
    coverage=dict(missing=[k for k in PHASES if k not in row["source_group_metrics"]],
      outside_marker=[name for x,y,name,*_ in row["source_phase_annotations"] if not a<=x<=y<=b])
    require(not coverage["missing"] and not coverage["outside_marker"],"Full productive phase marker coverage")
    counts=Counter(name for x,y,name,tid in d["annotations"])
    require(counts["SFT31/manual_centered/forward/rank2/update1"]==120
      and counts["SFT31/manual_centered/backward/rank2/update1"]==60,"Actual manual source120FW/60VJP trace scopes")
    base_ns=row["trace_header"].get("baseTimeNanoseconds",row["trace_header"].get("baseTimeNs"))
    clocks=dict(CPU_anchors=companion["clock_anchors"],boot_id=companion["boot_id"],trace_baseTime_ns=base_ns,
      crossrank_GPU_clock_calibration="unknown",GPU_clock_calibration_qualified=False)
    if type(base_ns) is int:
        bounds=[base_ns+int(Decimal(str(v))*1000) for v in (a,b)]
        clocks.update(CPU_marker_ns=bounds,CPU_marker_IST=[datetime.fromtimestamp(v/1e9,timezone(timedelta(hours=5,minutes=30))).isoformat() for v in bounds],
          within_CPU_capture_bracket=companion["clock_anchors"]["before_profile"]["realtime_ns"]<=bounds[0]<=bounds[1]<=companion["clock_anchors"]["after_profile"]["realtime_ns"])
    row.update(schema="centered_original6_rank2_complete_update_trace_readout_v1",status="DIAGNOSTIC_INTERVAL_UNIONS_ONLY",
      actual_binding=binding,complete_phase_coverage=coverage,clock_join=clocks,
      deterministic_fill_uninitialized_scope=companion["deterministic_fill_uninitialized_scope"],
      trace_fd_and_path_stats_unchanged=True,first_fresh_trace_SHA256=True,wire_bandwidth=None,DRAM_bandwidth=None,
      dropped_events="unknown unless independentlyreported",useful_MFU=None,qualified_speedup=False,
      qualification=dict.fromkeys(("numerical","pilot","performance","broader_quality","sustained","hardware_limit"),False))
    row["limits"]=["Only rank2 productive update1, within instrumented original6 learner. No distributed criticalpath, other-rank MFU or bandwidth inference.",
      "Non-NCCL kernel residence includes fill/packing and is not useful tensor-core utilization. Nested source, compute/NCCL/copy/fill intervals overlap and cannotbeadded.",
      "Unique same-thread runtime/source containment supports attribution; indirect/autograd ownership, ambiguous correlation and missing sources remainunknown.",
      "Fill getterTrue plus float fill launches does not prove NaN-poison values or removalbenefit. A controlled arithmetic-preserving follow-up is required.",
      "Idle is no tracked event in this trace domain; dropped events/clockmapping/profiler overhead remainunknown. No state/quality/600s qualification."]
    return row


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--run",action="store_true");parser.add_argument("--root-review",type=Path);parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if not args.run:print('{"default_off":true,"actual_trace_reads":0,"GPU_calls":0}');return
    require(os.sched_getaffinity(0)=={46} and os.environ.get("CUDA_VISIBLE_DEVICES")==""
      and all(os.environ.get(k)=="1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")),"CPU46/math1/noCUDA")
    require(os.environ.get("IJSON_BACKEND") in (None,"yajl2_c"),"Installed C backend")
    require(args.root_review and args.output and not args.output.exists() and args.output.parent.resolve()==HERE,"Append-only root-bound report")
    resource.setrlimit(resource.RLIMIT_AS,(COST["RAM_bytes"],)*2);resource.setrlimit(resource.RLIMIT_FSIZE,(COST["report_bytes"],)*2);signal.alarm(COST["wall_seconds"])
    began=time.monotonic();metadata=Metadata();review,_=metadata.get(args.root_review)
    metadata.get(__file__,review["reader"])
    for name,digest in review["source_sha256"].items():require(metadata.get(name)[1]["sha256"]==digest,"Frozen parserdependency")
    try:row=read_actual(review,metadata)
    except (ValueError,KeyError,FileNotFoundError,MemoryError) as error:
        row=dict(schema="centered_original6_rank2_trace_failure_v1",status="HELD_TRACE_READER_FAILURE",
          failure=dict(type=type(error).__name__,message=str(error)[:4096]),partial_read_progress=dict(TraceProgress),qualification_all_held=True)
    row["CPU_resources"]=dict(affinity=[46],math_threads=1,AS_cap_bytes=COST["RAM_bytes"],wall_seconds=time.monotonic()-began,
      peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,metadata_source_bytes=metadata.bytes,
      raw_trace_logical_bytes=TraceProgress["logical_raw_bytes"],trace_passes_started=TraceProgress["passes_started"],trace_pass_completed=TraceProgress["completed"],GPU_calls=0,tensor_reference_payload_bytes=0)
    require(not any(k in sys.modules for k in ("torch","triton","numpy","transformers","safetensors")),"No frameworkimports")
    raw=json.dumps(row,indent=2,allow_nan=False)+"\n";require(len(raw.encode())<=COST["report_bytes"],"8MiB report")
    with args.output.open("x") as stream:stream.write(raw)
    print(json.dumps({"status":row["status"],"wall_seconds":row["CPU_resources"]["wall_seconds"],"raw_trace_logical_bytes":TraceProgress["logical_raw_bytes"]}));signal.alarm(0)


if __name__=="__main__":main()
