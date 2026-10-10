"""Default-off, one-pass CPU attribution of the source-closed rank2 Adam1 trace."""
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
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = "sft31-current-sharded-MLP-replay-resume-20261010-"
PROPOSAL = HERE / (PREFIX + "profile-trace-reader-proposal-v3.json")
AP = HERE / (PREFIX + "profile-trace-reader-admitted-plan-v3.json")
STREAM = HERE / "sft31-current-raw-resident-complete-profile-resume-20261009-closed-readout-reader-v1.py"
PHASES = ("SFT/forward", "SFT/backward", "SFT31/gradient_validation_clip", "SFT31/norm_all_reduce", "SFT/optimizer", "SFT31/final_sync")
PRIVATE = ("SFT31/frozen_BF16_input_VJP/", "SFT31/frozen_BF16_reconstruction/",
           "SFT31/replica_attention_complete_backward/", "SFT31/replica_QK_softmax_PV_recompute/",
           "SFT31/replica_nested_attention_grad/", "SFT31/layer_protocol/",
           "SFT31/diagnostic_gradient_hash_CPU_readback", "SFT31/diagnostic_saved_gradient_CPU_copy",
           "SFT31/clip_norm_scalar_readback")


def require(value, message):
    if not value: raise ValueError(message)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def file_stat(path):
    s = Path(path).stat(); return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


class Metadata:
    def __init__(self): self.cache = {}; self.bytes = 0
    def get(self, path, expected=None):
        path = Path(path).resolve()
        require(path.suffix in (".json", ".py", ".md") and not path.name.endswith(".trace.json"), "Small metadata/source only")
        if str(path) not in self.cache:
            require(path.stat().st_size <= 8 * 2**20, "Small metadata cap")
            raw = path.read_bytes(); self.bytes += len(raw)
            require(self.bytes <= 32 * 2**20, "Metadata/source aggregate cap")
            self.cache[str(path)] = (raw, dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
        raw, pin = self.cache[str(path)]
        if expected is not None: require(pin == expected, "Exact small evidence pin: " + str(path))
        return json.loads(raw) if path.suffix == ".json" else raw.decode(), pin


def parser_source(stream):
    source, _ = stream.parser_source()
    seams = (
        ("path=ART/f'rank{rank}.update{update}.trace.json'", "path=ART/f'rank{rank}.trace.json'"),
        ("path.stat().st_size<=512*2**20", "path.stat().st_size<=256*2**20"),
        ("parents=sorted(v for v in bythread[tid] if v[2].startswith('SFT31/critical/'))",
         "parents=sorted(v for v in bythread[tid] if v[2].startswith(('SFT31/critical/',*PRIVATE)))"),
        ("cls=launch_scopes[corr].rsplit('/',1)[1];direct_spans[cls].append((x,y))",
         "scope_name=launch_scopes[corr];cls=next((prefix.rstrip('/') for prefix in PRIVATE if scope_name.startswith(prefix)),scope_name.rsplit('/',1)[1]);direct_spans[cls].append((x,y))"),
        ("len(gpu)<=1000000 and len(runtime)<=1000000", "len(gpu)<=500000 and len(runtime)<=500000"),
        ("            annotations.append((a,b,name,e['tid']))\n", "            annotations.append((a,b,name,e['tid']))\n            require(len(annotations)<=100000,'Bounded annotation events at insertion')\n"),
        ("runtime={};waits=[]", "runtime={};waits=[];runtime_all=[]"),
        ("            corr=args.get('correlation')\n", "            corr=args.get('correlation')\n            runtime_all.append((a,b,name,e['tid'],corr));require(len(runtime_all)<=500000,'Bounded all runtime events')\n"),
        ("return dict(rank=rank,status=", "return dict(_details=dict(gpu=gpu,runtime=runtime,runtime_all=runtime_all,annotations=annotations,idle=idle,compute=compute,nccl=nccl,copies=copies),rank=rank,status="),
    )
    for before, after in seams:
        require(source.count(before) == 1, "Exact retained parser seam")
        source = source.replace(before, after, 1)
    inverse = source
    for before, after in reversed(seams): inverse = inverse.replace(after, before, 1)
    require(inverse == stream.parser_source()[0], "Whole retained parser inverse")
    ast.parse(source); return source, seams


def checked_trace(stream, expected_stat):
    full=Path(stream.__file__).read_text();node=next(n for n in ast.parse(full).body if isinstance(n,ast.ClassDef) and n.name=="Trace")
    original_source="".join(full.splitlines(keepends=True)[node.lineno-1:node.end_lineno]);source=original_source
    seams=(("backend.items(Hashed(),\"traceEvents.item\",use_float=True)", "backend.items(Hashed(),\"traceEvents.item\",use_float=False)"),
        ('require(isinstance(event,dict),"Object trace event");yield event',
         'require(isinstance(event,dict),"Object trace event")\n                    for key in ("ts","dur"):\n                        if isinstance(event.get(key),Decimal):event[key]=float(event[key])\n                    yield event'),
        ("        with self.path.open(\"rb\") as stream:\n",
        "        with self.path.open(\"rb\") as stream:\n            require(fd_stat(stream)==EXPECTED_STAT and file_stat(self.path)==EXPECTED_STAT, 'Immutable trace fd/file before parse')\n"),
        ("digest.update(block);read_bytes+=len(block)\n", "digest.update(block);read_bytes+=len(block)\n                        require(read_bytes<=256*2**20, 'One-pass trace read cap')\n"),
        ("        require(read_bytes==self.path.stat().st_size,\"One complete hash/parser pass\")\n",
         "            require(fd_stat(stream)==EXPECTED_STAT and file_stat(self.path)==EXPECTED_STAT, 'Immutable trace fd/file after parse')\n        require(read_bytes==self.path.stat().st_size,\"One complete hash/parser pass\")\n"))
    for before,after in seams:
        require(source.count(before)==1,"Exact retained streaming fd seam");source=source.replace(before,after,1)
    inverse=source
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    require(inverse==original_source,"Whole retained C streaming inverse")
    def fd_stat(file):
        s=os.fstat(file.fileno());return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]
    namespace={**vars(stream),"EXPECTED_STAT":expected_stat,"fd_stat":fd_stat,"file_stat":file_stat,"Decimal":Decimal}
    exec(compile(source,str(Path(__file__))+":immutable_stream","exec"),namespace)
    return namespace["Trace"]


def scope_group(name):
    if name.startswith("SFT31/layer_protocol/"): return "/".join(name.split("/")[:3])
    for prefix in PRIVATE:
        if name.startswith(prefix): return prefix.rstrip("/")
    if name.startswith("SFT31/critical/") and name.endswith("/FSDPParamGroup"):
        return "FSDP/" + name.rsplit("/", 2)[1]
    if name in PHASES: return name
    return None


def classify(row, functions):
    """Source ancestors, with unions for each scope; nested scopes intentionally overlap."""
    d = row.pop("_details"); merged, length, overlap = (functions[k] for k in ("merged", "length", "overlap"))
    a, b = (row["complete_update"][k] for k in ("start_trace_us", "end_trace_us"))
    def clip(spans): return [(max(a,x),min(b,y)) for x,y in spans if max(a,x)<min(b,y)]
    def complement(spans):
        result=[]; cursor=a
        for x,y in merged(clip(spans)):
            if cursor<x: result.append((cursor,x))
            cursor=max(cursor,y)
        if cursor<b: result.append((cursor,b))
        return result
    parents=defaultdict(list); cpu_scopes=defaultdict(list)
    for x,y,name,tid in d["annotations"]:
        group=scope_group(name)
        if group is not None: parents[tid].append((x,y,group)); cpu_scopes[group].append((x,y))
    launches=defaultdict(list); launch_api=[]; all_runtime=[]; sync=[]
    for x,y,name,tid,corr in d["runtime_all"]:
        all_runtime.append((x,y))
        if any(token in name for token in ("Launch", "Memcpy", "Memset")): launch_api.append((x,y))
        if "Synchronize" in name: sync.append((x,y))
    for corr,r in d["runtime"].items():
        if r is None: continue
        x,y,name,tid,*_=r; launches[tid].append((x,y,corr))
    ancestry={}
    for tid,items in launches.items():
        ordered=sorted(parents[tid]); cursor=0; active=[]
        for x,y,corr in sorted(items):
            while cursor<len(ordered) and ordered[cursor][0]<=x: active.append(ordered[cursor]); cursor+=1
            active=[v for v in active if v[1]>=x]
            ancestry[corr]={v[2] for v in active if v[1]>=y}
    gpu_scopes=defaultdict(lambda:defaultdict(list)); scope_counts=Counter(); unknown=defaultdict(list)
    for x,y,name,kind,corr,*_ in d["gpu"]:
        if not clip([(x,y)]): continue
        if d["runtime"].get(corr) is None: unknown["missing_or_ambiguous_runtime"].append((x,y)); continue
        names=ancestry.get(corr,set())
        if not names: unknown["no_enclosing_target_source"].append((x,y))
        for group in names: gpu_scopes[group][kind].append((x,y)); scope_counts[group]+=1
    scopes={}
    for group in sorted(set(cpu_scopes)|set(gpu_scopes)):
        gpu=gpu_scopes[group]; all_gpu=[span for spans in gpu.values() for span in spans]
        scopes[group]=dict(CPU_union_seconds=length(clip(cpu_scopes[group])),CPU_scope_count=len(cpu_scopes[group]),
            GPU_correlated_union_seconds=length(clip(all_gpu)),GPU_compute_union_seconds=length(clip(gpu["compute"])),
            GPU_NCCL_residence_union_seconds=length(clip(gpu["nccl"])),GPU_copy_memset_union_seconds=length(clip(gpu["copy_memset"])),
            GPU_idle_overlap_seconds=overlap(clip(cpu_scopes[group]),d["idle"]),correlated_GPU_events=scope_counts[group])
    categories={"compute":d["compute"],"NCCL":d["nccl"],"copy_memset":d["copies"]}
    row["GPU_category_overlaps_seconds"]={left+"_with_"+right:overlap(categories[left],categories[right]) for left,right in (("compute","NCCL"),("compute","copy_memset"),("NCCL","copy_memset"))}
    row["source_ancestor_correlated_metrics"]=scopes
    row["unknown_source_GPU_union_seconds"]={k:length(clip(v)) for k,v in unknown.items()}
    gaps=complement(launch_api)
    row["CPU_dispatch_observations"]=dict(launch_copy_memset_API_union_seconds=length(clip(launch_api)),
        all_runtime_API_union_seconds=length(clip(all_runtime)),synchronize_API_union_seconds=length(clip(sync)),
        no_launch_API_union_seconds=length(gaps),GPU_idle_overlap_with_no_launch_API_seconds=overlap(gaps,d["idle"]),
        GPU_idle_overlap_with_synchronize_API_seconds=overlap(clip(sync),d["idle"]),
        scope="Host API spans and complements; a gap can include useful Python/CPU work or queued asynchronous work. No causal starvation or removable-delay claim.")
    require(abs(row["GPU_busy_union_seconds"]+row["GPU_idle_union_seconds"]-(b-a)/1e6)<1e-7, "GPU tracked busy/idle partition")
    row["GPU_accounting_scope"]="Non-NCCL kernel residence, NCCL-named kernel residence and copy/memset unions can overlap; busy is their union. Idle is no tracked event in this trace domain. Kernels are not attributed by GEMM names."
    return row


def admission(path, metadata):
    require(Path(path).resolve()==AP, "Exact root-admitted reader AP")
    proposal,_=metadata.get(PROPOSAL); plan,_=metadata.get(path)
    require(set(plan)==set(proposal) and proposal["default_off"] is True and proposal["dispatch_allowed"] is False
        and plan["default_off"] is False and plan["dispatch_allowed"] is True, "Explicit CPU-only reader admission")
    mutable={"default_off","dispatch_allowed","source_sha256","actual_binding","root_review"}
    require(all(plan[k]==v for k,v in proposal.items() if k not in mutable), "Protected reader cost/scope")
    review=plan["root_review"]; reviewed,_=metadata.get(review["path"],review)
    require(reviewed["source_review_passed"] is True and reviewed["all_qualification_held"] is True, "Source/cost review only")
    require(plan["source_sha256"]=={**proposal["source_sha256"],str(PROPOSAL):metadata.get(PROPOSAL)[1]["sha256"],review["path"]:review["sha256"]}, "Exact reader source registry")
    for name,digest in plan["source_sha256"].items(): require(metadata.get(name)[1]["sha256"]==digest,"Pinned reader source")
    return plan


def read_actual(plan, metadata):
    binding=plan["actual_binding"]; require(binding is not None, "Actual C0/source/trace bindings required")
    job=ROOT/"benchmarks/results/training_perf/gpu_queue/jobs"/plan["job_label"]; art=job/"worker/candidate"
    outer,_=metadata.get(binding["C0"]["path"],binding["C0"])
    closure,_=metadata.get(binding["source_closure"]["path"],binding["source_closure"])
    mf,_=metadata.get(binding["MF"]["path"],binding["MF"])
    require(binding["C0"]["path"]==str(job/"receipt.json") and outer["exit_code"]==0 and outer["timed_out"] is False
        and outer["gpus"]==list(range(6)), "Actual successful closed six-GPU C0")
    require(closure["passed"] is True and closure["current_and_archived_sources_closed"] is True
        and closure["job_label"]==plan["job_label"] and closure["MF"]==binding["MF"]
        and closure["executed_training_source_sha256"]==plan["executed_training_source_sha256"]
        and mf["label"]==plan["job_label"] and mf["gpus"]==list(range(6)), "Actual source-closed profile cohort")
    companion,cp=metadata.get(binding["companion"]["path"],binding["companion"])
    boot,_=metadata.get(binding["boot"]["path"],binding["boot"])
    trace_ref=binding["trace"]; trace_path=art/"rank2.trace.json"
    require(cp["path"]==str(art/"rank2.critical-modules.json") and binding["boot"]["path"]==str(art/"rank2.boot.json")
        and trace_ref["path"]==str(trace_path) and file_stat(trace_path)==binding["trace_stat"]
        and 0<trace_ref["bytes"]<=256*2**20 and trace_ref["bytes"]==trace_path.stat().st_size, "Exact rank2 trace/companion paths and immutable stat")
    require(trace_ref["sha256"] is None or (isinstance(trace_ref["sha256"],str) and len(trace_ref["sha256"])==64),"Prior trace SHA is explicitly unknown or pinned")
    require(companion["rank"]==2 and companion["pid"]==boot["pid"] and companion["profile_update"]==1
        and companion["original_methods_restored"] is True and companion["executed_source_fork_sha256"]==plan["executed_training_source_sha256"]
        and companion["trace_bytes"]==trace_ref["bytes"] and len(companion["module_calls"])<=16384, "Actual completed restored source companion")
    require(all(companion[k] is False for k in ("record_shapes","with_stack","profile_memory","FunctionEvent_decoding","key_averages_table","prefetch_policy_modified"))
        and companion["new_CUDA_synchronization_calls"]==0 and companion["tensor_values_captured"]==companion["tensor_references_retained"]==0, "Original passive profile contract")
    stream=load(STREAM,"pinned_retained_C_stream");source,_=parser_source(stream)
    namespace={"__file__":str(stream.OLD),"__name__":"rank2_Adam1_trace_reader","PRIVATE":PRIVATE}
    exec(compile(source,str(Path(__file__))+":retained_inverse","exec"),namespace)
    namespace.update(ART=art,Trace=checked_trace(stream,binding["trace_stat"]))
    # Supply already pinned boot data, avoiding another metadata read in recover().
    namespace["read"]=lambda path: metadata.get(path)[0]
    row=namespace["recover"](2,1)
    require(row["trace"]["path"]==trace_ref["path"] and row["trace"]["bytes"]==trace_ref["bytes"]
        and (trace_ref["sha256"] is None or row["trace"]["sha256"]==trace_ref["sha256"])
        and file_stat(trace_path)==binding["trace_stat"], "Exact bytes/stat and fresh SHA after one trace hash/parser pass")
    row["fresh_trace_hash_matches_prior_pin"]=None if trace_ref["sha256"] is None else True
    row["trace_fd_and_path_stats_unchanged"]=True
    labels=row.pop("source_labels")
    require(len(labels)==len(companion["module_calls"]), "Full scalar companion/source-label join")
    for call in companion["module_calls"]:
        require(labels[call["ordinal"]]==dict(label=call["label"],phase=call["source_phase"],module_name=call["module_name"],module_class=call["module_class"]), "Exact call ordinal/name/phase")
    row=classify(row,namespace)
    a,b=(row["complete_update"][k] for k in ("start_trace_us","end_trace_us"))
    row["complete_phase_coverage"]={"missing":[k for k in PHASES if k not in row["source_group_metrics"]],
        "outside_marker":[name for x,y,name,*_ in row["source_phase_annotations"] if not a<=x<=y<=b]}
    base=row["trace_header"].get("baseTimeNanoseconds",row["trace_header"].get("baseTimeNs"))
    clocks=dict(CPU_anchors=companion["clock_anchors"],boot_id=companion["boot_id"],trace_baseTime_ns=base,
        crossrank_GPU_clock_calibration="unknown",GPU_clock_calibration_qualified=False)
    if type(base) is int:
        bounds=[base+int(Decimal(str(v))*1000) for v in (a,b)]
        clocks.update(CPU_marker_ns=bounds,CPU_marker_IST=[datetime.fromtimestamp(v/1e9,timezone(timedelta(hours=5,minutes=30))).isoformat() for v in bounds],
            within_CPU_capture_bracket=companion["clock_anchors"]["before_profile"]["realtime_ns"]<=bounds[0]<=bounds[1]<=companion["clock_anchors"]["after_profile"]["realtime_ns"])
    row.update(schema="large_SFT_rank2_Adam1_source_correlated_trace_result_v1",status="DIAGNOSTIC_INTERVAL_UNIONS_ONLY",actual_binding=binding,clock_join=clocks,
        wire_bandwidth="unknown",DRAM_bandwidth="unknown",dropped_events="unknown unless independently reported by profiler",
        indirect_autograd_or_adapter_ownership="unknown unless actual source/sequence/launch evidence establishes it",
        qualified_speedup=False,qualification={k:False for k in ("numerical","pilot","performance","broader_quality","sustained","hardware_limit")})
    row["limits"] = ["Actual scalar companion labels are joined exactly; source launch attribution uses unique runtime correlation and same-thread enclosing annotation. Indirect/autograd ownership is unknown.",
        "GPU idle is no tracked kernel/copy in this trace domain. Ignored or dropped events and clock mapping error can affect coverage.",
        "Kernel event duration sums can overlap; interval unions and their intersections are the wall-clock scopes.",
        "Nested source-ancestor metrics overlap and cannot be added. Decoder work nests inside input VJP; recompute/nested-gradient work nests inside complete attention backward.",
        "Launch gaps and source-scope overlap are observations, not demonstrated removable cost. NCCL residence can include waits and does not measure PCIe wire bandwidth.",
        "Only rank2/update1 is observed. Profiler overhead, GPU clock mapping and distributed critical path remain unqualified; the 600-productive-second MFU milestone is not measured.",
        "C0/source closure and passive scalar companion are verified; terminal state tensors and numerical/training quality are outside this reader."]
    return row


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--run",action="store_true");parser.add_argument("--plan",type=Path);parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if not args.run: print('{"default_off":true,"GPU_calls":0,"actual_trace_reads":0}');return
    require(sorted(os.sched_getaffinity(0))==[44] and os.environ.get("CUDA_VISIBLE_DEVICES")==""
        and all(os.environ.get(k)=="1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")), "CPU44/math1/CUDA hidden")
    require(os.environ.get("IJSON_BACKEND") in (None,"yajl2_c"), "Installed C JSON backend")
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));resource.setrlimit(resource.RLIMIT_FSIZE,(8*2**20,8*2**20));signal.alarm(120)
    require(args.output and not args.output.exists() and args.output.resolve().parent==HERE and args.output.name.startswith(PREFIX+"profile-trace-reader-result-"), "Append-only owned scalar report")
    began=time.monotonic(); metadata=Metadata(); plan=admission(args.plan,metadata); row=read_actual(plan,metadata)
    row["CPU_resources"]=dict(affinity=[44],math_threads=1,AS_cap_bytes=2**30,elapsed_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,metadata_source_bytes=metadata.bytes,
        trace_passes=1,trace_bytes=row["trace"]["bytes"],GPU_calls=0,tensor_payload_bytes=0)
    raw=json.dumps(row,indent=2,allow_nan=False)+"\n";require(len(raw.encode())<=8*2**20,"Scalar report cap8MiB")
    with args.output.open("x") as out: out.write(raw)
    print(json.dumps(dict(report=str(args.output),complete_update_seconds=row["complete_update"]["seconds"],CPU_seconds=row["CPU_resources"]["elapsed_seconds"])))


if __name__=="__main__": main()
