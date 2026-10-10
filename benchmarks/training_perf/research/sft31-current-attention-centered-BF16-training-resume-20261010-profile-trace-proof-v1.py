"""Tiny real C-backend/parser fixtures only; no actual experiment trace reads."""
import ast
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
PREFIX="sft31-current-attention-centered-BF16-training-resume-20261010-"


def check():
    assert os.sched_getaffinity(0)=={46} and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    assert all(os.environ.get(k)=="1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"))
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,)*2);signal.alarm(90)
    began=time.monotonic();checks=[]
    path=HERE/(PREFIX+"profile-trace-reader-v1.py")
    spec=importlib.util.spec_from_file_location("new_centered_trace_reader",path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    stream=m.old.load(m.old.STREAM,"actual_retained_C_source")
    source,seams=m.parser_source(stream);assert len(seams)==13;checks.append("13 exact bounded-parser seams with whole retained inverse")
    import ijson.backends.yajl2_c as backend
    large=10159970886764011175
    raw=('{"traceEvents":[{"ph":"X","cat":"kernel","name":"nccl","ts":1.1,"dur":0.2,"args":{"Comms Id":'+str(large)+'}}]}').encode()
    try:list(backend.items(io.BytesIO(raw),"traceEvents.item",use_float=True))
    except backend.common.JSONError as error:assert "integer overflow" in str(error)
    else:raise AssertionError("Original uint64 overflow not reproduced")
    with tempfile.TemporaryDirectory(prefix="centered-trace-tiny-") as directory:
        root=Path(directory);tiny=root/"large-id.trace.json";tiny.write_bytes(raw)
        iterator=m.checked_trace(stream,m.file_stat(tiny))(tiny);events=list(iterator)
        assert events[0]["args"]["Comms Id"]==large and type(events[0]["args"]["Comms Id"]) is int
        assert events[0]["ts"]==1.1 and events[0]["dur"]==0.2 and iterator.sha256==hashlib.sha256(raw).hexdigest()
        assert m.TraceProgress["logical_raw_bytes"]==len(raw)
        checks.append("REAL yajl2_c uint64 identity and boundary-only fractional timing conversion/progress globals")
        art=root/"benchmarks/results/training_perf/gpu_queue/jobs"/m.JOB_LABEL/"worker/candidate";art.mkdir(parents=True)
        pid=77;tid=88;events=[]
        def event(cat,name,a,duration,args=None):
            e=dict(ph="X",cat=cat,name=name,ts=a,dur=duration,pid=pid,tid=tid)
            if args is not None:e["args"]=args
            events.append(e)
        event("user_annotation","SFT31/complete_update",0,1000)
        for phase,a,d in zip(m.PHASES,(0,300,700,730,850,950),(300,400,150,30,100,50)):event("user_annotation",phase,a,d)
        label="SFT31/critical/rank2/update1/forward/call0/unshard/FSDPParamGroup"
        event("user_annotation",label,0,2)
        for phase,total,start in (("forward",120,80),("backward",60,400)):
            for i in range(total):
                event("user_annotation","SFT31/manual_centered/"+phase+"/rank2/update1",
                  5 if phase=="forward" and i==0 else 310 if phase=="backward" and i==0 else start+i,
                  40 if i==0 else .4)
        event("cpu_op","aten::empty",20,20);event("cpu_op","aten::fill_",22,8)
        event("cuda_runtime","cudaLaunchKernel",25,.2,{"correlation":1})
        event("kernel","vectorized_elementwise_kernel<FillFunctor<float>>",31,20,{"correlation":1})
        event("cuda_runtime","cudaLaunchKernel",27,.2,{"correlation":2})
        event("kernel","gemm_output_write",40,30,{"correlation":2})
        event("cuda_runtime","cudaLaunchKernel",50,.2,{"correlation":3})
        event("kernel","ncclKernel",50,50,{"correlation":3,"Comms Id":large})
        event("gpu_memcpy","Memcpy HtoD",80,30,{"bytes":32})
        event("cpu_op","aten::zero_",312,10)
        event("cuda_runtime","cudaLaunchKernel",315,.2,{"correlation":4})
        event("kernel","vectorized_elementwise_kernel<FillFunctor<float>>",330,30,{"correlation":4})
        event("kernel","unattributed_gemm",600,10,{"correlation":999})
        event("kernel","vectorized_elementwise_kernel<FillFunctor<float>>",620,5,{"correlation":998})
        event("kernel","vectorized_elementwise_kernel<FillFunctor<c10::BFloat16>>",640,6,{})
        event("gpu_memset","Memset(Device)",660,2,{})
        trace=art/"rank2.trace.json";trace.write_text(json.dumps(dict(traceEvents=events,baseTimeNanoseconds=0)))
        before=m.file_stat(trace)
        companion=dict(rank=2,pid=pid,boot_id="syntheticboot",profile_update=1,original_methods_restored=True,
          executed_source_fork_sha256=m.EXPECTED_BODY,trace_bytes=trace.stat().st_size,
          deterministic_fill_uninitialized_scope=dict(before_profile=True,first_manual_forward=True,first_manual_backward=True,after_restore=True,policy_mutated_by_observer=False),
          clock_anchors=dict(before_profile=dict(realtime_ns=0),after_profile=dict(realtime_ns=1000000)),
          module_calls=[dict(ordinal=0,label=label,source_phase="forward",module_name="unshard",module_class="FSDPParamGroup")])
        def pin(name,value):
            blob=json.dumps(value).encode();return dict(path=str(name),bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest())
        cp=pin(art/"rank2.critical-modules.json",companion);boot=dict(pid=pid);bp=pin(art/"rank2.boot.json",boot)
        mf=dict(label=m.JOB_LABEL);mp=pin(root/"MF.json",mf)
        c0=dict(exit_code=0,timed_out=False,gpus=list(range(6)));c0p=pin(art.parents[1]/"receipt.json",c0)
        # art.parents[1] is the jobs directory; bind actual expected job receipt path.
        c0p=pin(art.parent.parent/"receipt.json",c0)
        runtime=dict(runtime_metadata_closure_passed=True,
          source_archive_closure=dict(passed=True,current_and_archived_sources_closed=True,job_label=m.JOB_LABEL,MF=mp),
          rank2_profile_observer=dict(pid=pid,boot_id="syntheticboot",trace=dict(path=str(trace),dev=before[0],ino=before[1],size=before[2],mtime_ns=before[3])),
          actual_metadata={cp["path"]:cp})
        rp=pin(root/"runtime.json",runtime)
        class FixtureMetadata:
            def __init__(self):self.values={rp["path"]:runtime,mp["path"]:mf,c0p["path"]:c0,cp["path"]:companion,bp["path"]:boot}
            def get(self,path,expected=None):
                value=self.values[str(path)];p=pin(path,value)
                if expected is not None:assert p==expected
                return copy.deepcopy(value),p
        review=dict(root_authorized_after_C0=True,source_review_passed=True,cost=m.COST,
          actual_binding=dict(runtime_closure=rp,MF=mp,C0=c0p,companion=cp,boot=bp,trace_SHA256=None))
        original_root=m.ROOT;m.ROOT=root;m.TraceProgress.update(logical_raw_bytes=0,passes_started=0,completed=False)
        row=m.read_actual(review,FixtureMetadata());m.ROOT=original_root
        assert row["complete_update"]["seconds"]==.001 and row["complete_phase_coverage"]==dict(missing=[],outside_marker=[])
        assert row["trace"]["sha256"]==hashlib.sha256(trace.read_bytes()).hexdigest() and m.TraceProgress["passes_started"]==1
        assert row["trace_fd_and_path_stats_unchanged"] and m.file_stat(trace)==before
        checks.append("Actual read_actual execution on fully bound tiny synthetic profile: labels/phases/manual120+60/fd/hash/onepass")
        fill=row["fill_kernel_diagnostics"]["categories"]
        assert fill["float_fill_inside_empty_allocation_CPU_op"]["launches"]==1
        assert fill["float_fill_inside_explicit_zero_CPU_op"]["launches"]==1
        assert fill["float_fill_CPU_role_unknown"]["launches"]==1
        assert fill["other_dtype_fill_kernel"]["launches"]==1 and fill["GPU_memset_value_unknown"]["launches"]==1
        assert abs(row["fill_kernel_diagnostics"]["all_named_fill_union_seconds"]-61e-6)<1e-12
        checks.append("NamedFP32 allocation/explicitzero/unknown fills separated from BF16/outputwrites/memset")
        assert row["GPU_busy_union_seconds"]+row["GPU_idle_union_seconds"]==.001
        assert row["GPU_category_overlaps_seconds"]["compute_with_NCCL"]>0
        assert row["unknown_source_GPU_union_seconds"]["missing_or_ambiguous_runtime"]>0
        checks.append("Same-rank busy/idle union partition and NCCL/copy/source overlap with unknown correlations")
        namespace={"__file__":str(stream.OLD),"PRIVATE":m.PRIVATE,"FILL_CPU_NAMES":m.FILL_CPU_NAMES,"COST":m.COST}
        exec(compile(source,str(path)+":actual_capped_fixture","exec"),namespace)
        namespace.update(ART=art,Trace=m.checked_trace(stream,before),read=lambda path:boot)
        for key,limit,message in (("annotations",2,"annotation"),("runtime_events",2,"runtime"),("GPU_events",1,"trace maps"),("distinct_kernel_names",1,"kernel names")):
            saved=m.COST[key];m.COST[key]=limit
            try:namespace["recover"](2,1)
            except ValueError as error:assert message.lower() in str(error).lower(),(key,error)
            else:raise AssertionError("Insertion guard failed: "+key)
            finally:m.COST[key]=saved
        checks.append("Actual annotation/runtime/GPU/kernelname insertion overflow rejects without oldGPU-only capgap")
        wrong=list(before);wrong[3]+=1
        try:list(m.checked_trace(stream,wrong)(trace))
        except ValueError:pass
        else:raise AssertionError("Wrongstat accepted")
        truncated=root/"truncated.trace.json";truncated.write_text('{"traceEvents":[{"ph":"X"}')
        try:list(m.checked_trace(stream,m.file_stat(truncated))(truncated))
        except ValueError:pass
        else:raise AssertionError("TruncatedJSON accepted")
        checks.append("Actual C iterator wrongstat and truncatedJSON failures retained")
    assert not any(k in sys.modules for k in ("torch","triton","numpy","transformers","safetensors"))
    checks.append("No actual900MB trace/tensor/reference/framework/GPU/API/queue work")
    signal.alarm(0)
    return dict(schema="centered_original6_profile_trace_reader_focused_source_proof_v1",passed=True,
      checks=checks,checks_count=len(checks),CPU_seconds=time.monotonic()-began,
      reader_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),actual_experiment_rawtrace_bytes=0,
      synthetic_streamed_trace_bytes=before[2]+len(raw),actual_root_admission_executed=False,
      standins="Tiny syntheticC0/runtime/MF/companion/boot only. REAL compiledrecover/classify/onepass Citerator and mainread_actual are executed.",
      old_successful_suites_replayed=False,qualification_all_held=True)


if __name__=="__main__":
    if "--check" not in sys.argv:print('{"default_off":true,"actual_trace_reads":0}')
    else:
        result=check();out=HERE/(PREFIX+"profile-trace-proof-v1.json")
        with out.open("x") as stream:json.dump(result,stream,indent=2);stream.write("\n")
        print(json.dumps(result))
