"""Bounded synthetic proof of the actual reader; no retained experiment traces."""
import hashlib
import importlib.util
from contextlib import redirect_stdout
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
PREFIX="sft31-current-sharded-MLP-replay-resume-20261010-"


def check():
    require=lambda v,m: (_ for _ in ()).throw(ValueError(m)) if not v else None
    require(sorted(os.sched_getaffinity(0))==[44] and os.environ.get("CUDA_VISIBLE_DEVICES")==""
        and all(os.environ.get(k)=="1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")),"CPU44/math1/CUDA hidden")
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(90);began=time.monotonic()
    source_metadata_open_bytes=0
    def bounded_source_audit(name,args):
        nonlocal source_metadata_open_bytes
        if name=="import" and (args[0]=="torch" or args[0].startswith("torch.")):raise AssertionError("Framework import")
        if name=="open" and isinstance(args[0],str):
            path=Path(args[0]);mode=args[1]
            if path.exists() and (mode is None or "r" in mode):
                assert not path.name.endswith(".safetensors")
                source_metadata_open_bytes+=path.stat().st_size
                assert source_metadata_open_bytes<=32*2**20
    sys.addaudithook(bounded_source_audit)
    spec=importlib.util.spec_from_file_location("MLP_trace_reader_source_proof",HERE/(PREFIX+"profile-trace-reader-v1.py"))
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    checks={};sys.argv=[str(reader.__file__)]
    with redirect_stdout(io.StringIO()) as held:reader.main()
    assert json.loads(held.getvalue())==dict(default_off=True,GPU_calls=0,actual_trace_reads=0)
    checks["actual_default_off_CLI"]=True
    stream=reader.load(reader.STREAM,"retained_stream_for_tiny_proof")
    source,seams=reader.parser_source(stream);inverse=source
    for before,after in reversed(seams): inverse=inverse.replace(after,before,1)
    assert inverse==stream.parser_source()[0];checks["whole_retained_parser_inverse"]=True
    def e(cat,name,ts,dur,corr=None,**args):
        if corr is not None: args["correlation"]=corr
        return dict(ph="X",cat=cat,name=name,ts=ts,dur=dur,pid=77,tid=9,args=args)
    label="SFT31/critical/rank2/update1/backward/call0/projection/Linear"
    events=[e("user_annotation","SFT31/complete_update",100,120),e("user_annotation","SFT/forward",100,10),
        e("user_annotation","SFT/backward",110,75),e("user_annotation",label,112,68),
        e("user_annotation","SFT31/frozen_BF16_input_VJP/rank2/update1/weight",115,55),
        e("user_annotation","SFT31/frozen_BF16_reconstruction/rank2/update1",120,10),
        e("cuda_runtime","cudaLaunchKernel",121,1,1),e("kernel","arbitrary_GEMM_name",124,4,1,device=0),
        e("cuda_runtime","cudaLaunchKernel",134,1,2),e("kernel","arbitrary_input_VJP_name",136,10,2,device=0),
        e("cuda_runtime","cudaLaunchKernel",150,1,3),e("kernel","nccl_reduce",154,12,3,device=0),
        e("user_annotation","SFT31/replica_attention_complete_backward/rank2/update1",159,10),
        e("user_annotation","SFT31/replica_nested_attention_grad/rank2/update1",160,8),
        e("cuda_runtime","cudaLaunchKernel",161,1,4),e("kernel","attention_kernel",162,4,4,device=0),
        e("kernel","unclassified_kernel",172,3,99,device=0),
        e("user_annotation","SFT31/gradient_validation_clip",185,15),
        e("user_annotation","SFT31/diagnostic_gradient_hash_CPU_readback",187,5),
        e("cuda_runtime","cudaMemcpyAsync",187.5,.5,5),e("gpu_memcpy","Memcpy DtoH",188,3,5,device=0,bytes=128),
        e("user_annotation","SFT31/clip_norm_scalar_readback",196,2),
        e("user_annotation","SFT31/norm_all_reduce",200,5),e("cuda_runtime","cudaLaunchKernel",202,1,6),e("kernel","nccl_norm",203,2,6,device=0),
        e("user_annotation","SFT/optimizer",205,9),e("cuda_runtime","cudaLaunchKernel",206,1,7),e("kernel","Adam",208,4,7,device=0),
        e("user_annotation","SFT31/final_sync",214,6),e("cuda_runtime","cudaDeviceSynchronize",215,4)]
    def ref(path,raw):return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    def write(path,value):
        raw=json.dumps(value).encode();path.write_bytes(raw);return ref(path,raw)
    with tempfile.TemporaryDirectory(prefix="MLP_reader_synthetic_") as temporary:
        reader.ROOT=Path(temporary);label_job="synthetic_rank2_update1";job=reader.ROOT/"benchmarks/results/training_perf/gpu_queue/jobs"/label_job
        art=job/"worker/candidate";art.mkdir(parents=True)
        trace=art/"rank2.trace.json";raw=json.dumps({"baseTimeNanoseconds":1000000000000000000,"traceEvents":events}).encode();trace.write_bytes(raw)
        boot=write(art/"rank2.boot.json",{"pid":77})
        mf=write(job/"manifest.json",{"label":label_job,"gpus":list(range(6))})
        c0=write(job/"receipt.json",{"exit_code":0,"timed_out":False,"gpus":list(range(6))})
        closure=write(job/"source-closure.json",{"passed":True,"current_and_archived_sources_closed":True,"job_label":label_job,"MF":mf,"executed_training_source_sha256":"synthetic_source"})
        companion=write(art/"rank2.critical-modules.json",dict(rank=2,pid=77,profile_update=1,original_methods_restored=True,
            executed_source_fork_sha256="synthetic_source",trace_bytes=len(raw),module_calls=[dict(ordinal=0,label=label,source_phase="backward",module_name="projection",module_class="Linear")],
            record_shapes=False,with_stack=False,profile_memory=False,FunctionEvent_decoding=False,key_averages_table=False,prefetch_policy_modified=False,
            new_CUDA_synchronization_calls=0,tensor_values_captured=0,tensor_references_retained=0,boot_id="synthetic",
            clock_anchors={"before_profile":{"realtime_ns":1000000000000000000},"after_profile":{"realtime_ns":1000000000000300000}}))
        binding=dict(C0=c0,source_closure=closure,MF=mf,companion=companion,boot=boot,trace={**ref(trace,raw),"sha256":None},trace_stat=reader.file_stat(trace))
        plan=dict(job_label=label_job,executed_training_source_sha256="synthetic_source",actual_binding=binding)
        reader.PROPOSAL=Path(temporary)/"reader-proposal.json";reader.AP=Path(temporary)/"reader-admitted-plan.json"
        reader_source=Path(reader.__file__);source_pin=ref(reader_source,reader_source.read_bytes())
        proposal=dict(default_off=True,dispatch_allowed=False,actual_binding=None,root_review=None,source_sha256={str(reader_source):source_pin["sha256"]},time_cap_seconds=120)
        proposal_pin=write(reader.PROPOSAL,proposal)
        review=write(Path(temporary)/"review.json",dict(source_review_passed=True,all_qualification_held=True))
        admitted={**proposal,"default_off":False,"dispatch_allowed":True,"actual_binding":binding,"root_review":review,
            "source_sha256":{**proposal["source_sha256"],proposal_pin["path"]:proposal_pin["sha256"],review["path"]:review["sha256"]}}
        write(reader.AP,admitted);assert reader.admission(reader.AP,reader.Metadata())==admitted
        write(reader.AP,{**admitted,"time_cap_seconds":121})
        try:reader.admission(reader.AP,reader.Metadata())
        except ValueError:pass
        else:raise AssertionError("Changed protected cost admitted")
        checks["actual_pristine_CPU_AP_admission_and_protected_cost_rejection"]=True
        trace_opens=[]
        def audit(name,args):
            if name=="open" and str(args[0])==str(trace): trace_opens.append(str(args[0]))
            if name=="import" and (args[0]=="torch" or args[0].startswith("torch.")): raise AssertionError("Framework import")
        sys.addaudithook(audit)
        row=reader.read_actual(plan,reader.Metadata());assert len(trace_opens)==1
        assert row["trace"]["sha256"]==hashlib.sha256(raw).hexdigest() and row["fresh_trace_hash_matches_prior_pin"] is None
        assert row["trace_fd_and_path_stats_unchanged"] is True
        checks["actual_full_reader_one_pass_hash_and_evidence_join"]=True
        close=lambda x,y: abs(x-y)<1e-12
        assert close(row["GPU_compute_union_seconds"],25e-6) and close(row["GPU_NCCL_union_seconds"],14e-6)
        assert close(row["GPU_copy_memset_union_seconds"],3e-6) and close(row["GPU_busy_union_seconds"],38e-6) and close(row["GPU_idle_union_seconds"],82e-6)
        assert close(row["GPU_category_overlaps_seconds"]["compute_with_NCCL"],4e-6)
        checks["overlapping_categories_union_and_busy_idle_partition"]=True
        m=row["source_ancestor_correlated_metrics"]
        assert close(m["SFT31/frozen_BF16_reconstruction"]["GPU_compute_union_seconds"],4e-6)
        assert close(m["SFT31/frozen_BF16_input_VJP"]["GPU_compute_union_seconds"],18e-6)
        assert close(m["SFT31/frozen_BF16_input_VJP"]["GPU_correlated_union_seconds"],26e-6)
        assert close(m["SFT31/replica_nested_attention_grad"]["GPU_compute_union_seconds"],4e-6)
        assert close(m["SFT31/diagnostic_gradient_hash_CPU_readback"]["GPU_copy_memset_union_seconds"],3e-6)
        assert close(row["unknown_source_GPU_union_seconds"]["missing_or_ambiguous_runtime"],3e-6)
        checks["source_ancestry_nesting_readbacks_and_unknown_work"]=True
        assert close(row["CPU_dispatch_observations"]["synchronize_API_union_seconds"],4e-6)
        assert not row["complete_phase_coverage"]["missing"] and not row["complete_phase_coverage"]["outside_marker"]
        assert row["clock_join"]["within_CPU_capture_bracket"] and row["wire_bandwidth"]=="unknown"
        assert all(v is False for v in row["qualification"].values())
        checks["complete_clip_Adam_sync_and_uncorrelated_synchronize_coverage"]=True
        trace.write_bytes(raw.replace(b"update1/backward/call0",b"update2/backward/call0"))
        stream_namespace={"__file__":str(stream.OLD),"__name__":"negative_tiny_parser","PRIVATE":reader.PRIVATE}
        exec(compile(source,"<tiny_retained_parser>","exec"),stream_namespace);stream_namespace.update(ART=art,Trace=stream.Trace)
        try:stream_namespace["recover"](2,1)
        except ValueError:pass
        else:raise AssertionError("Wrong update accepted")
        checks["wrong_update_rejected"]=True
        trace.write_bytes(b'{"traceEvents":[{"ph":')
        try:list(stream.Trace(trace))
        except ValueError:pass
        else:raise AssertionError("Truncated trace accepted")
        checks["truncated_C_stream_rejected"]=True
        try:reader.Metadata().get(trace)
        except ValueError:pass
        else:raise AssertionError("Trace admitted through metadata path")
        checks["actual_trace_cannot_be_reread_as_metadata"]=True
    assert not any(n=="torch" or n.startswith("torch.") for n in sys.modules)
    checks["no_GPU_framework_tensor_or_actual_experiment_trace_reads"]=True
    return dict(schema="MLP_rank2_Adam1_reader_synthetic_source_proof_v1",passed=all(checks.values()),checks=checks,
        CPU_seconds=time.monotonic()-began,source_metadata_read_open_bytes_upper_bound=source_metadata_open_bytes,
        synthetic_trace_only=True,actual_experiment_trace_reads=0,GPU_calls=0,tensor_payload_bytes=0,
        retained_parser_inverse=True,actual_root_AP_admission_executed=False,actual_runtime_attribution_verified=False,
        qualification={k:False for k in ("numerical","pilot","performance","broader_quality","sustained","hardware_limit")})


if __name__=="__main__":
    if "--check" not in sys.argv:print('{"default_off":true,"actual_trace_reads":0,"GPU_calls":0}')
    else:
        result=check();path=HERE/(PREFIX+"profile-trace-reader-proof-v1.json")
        with path.open("x") as stream:json.dump(result,stream,indent=2);stream.write("\n")
        print(json.dumps(dict(passed=result["passed"],checks=len(result["checks"]),CPU_seconds=result["CPU_seconds"])))
