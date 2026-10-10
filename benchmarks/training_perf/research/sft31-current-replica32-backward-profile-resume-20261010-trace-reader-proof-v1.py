"""Tiny actual streamed parser proof; no actual experiment traces."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
PREFIX="sft31-current-replica32-backward-profile-resume-20261010-trace-reader-"
sys.path.insert(0,str(HERE))
def check():
    began=time.monotonic();spec=importlib.util.spec_from_file_location("reader_source_proof",HERE/(PREFIX+"worker-v1.py"))
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader);checks={}
    runtime=reader.load(reader.RUNTIME,"original_metadata_source")
    source,seams=reader.metadata_source(runtime)
    assert "stream_file(" not in source and "validate_state(" not in source and "full_source_sha(" in source
    checks["exact_metadata_cutoff_before_all_tensor_and_terminal_scans"]=True
    import inspect
    inspect.signature(runtime.Budget).bind(source=128*2**20)
    checks["actual_reused_Budget_signature_bound"]=True
    stream=reader.load(reader.STREAM,"actual_retained_C_parser")
    source,seams=reader.parser_source(stream)
    inverse=source
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==stream.parser_source()[0]
    checks["whole_retained_parser_narrow_current_scope_inverse"]=True
    def event(cat,name,ts,dur,**args):return dict(ph="X",cat=cat,name=name,ts=ts,dur=dur,pid=77,tid=9,args=args)
    events=[event("user_annotation","SFT31/complete_update",100,100),event("user_annotation","SFT/forward",100,10),event("user_annotation","SFT/backward",110,70),
        event("user_annotation","SFT31/critical/rank0/update6/backward/call0/projection/Linear",112,60),
        event("user_annotation","SFT31/frozen_BF16_input_VJP/rank0/update6/spec_stem",115,20),
        event("cuda_runtime","cudaLaunchKernel",117,1,correlation=1),event("kernel","BF16_GEMM",118,10,correlation=1,device=0),
        event("cuda_runtime","cudaLaunchKernel",130,1,correlation=2),event("kernel","nccl_reduce",131,5,correlation=2,device=0),
        event("user_annotation","SFT31/replica_nested_attention_grad/rank0/update6",140,9),
        event("cuda_runtime","cudaLaunchKernel",142,1,correlation=4),event("kernel","attention_backward",143,4,correlation=4,device=0),
        event("cuda_runtime","cudaMemcpyAsync",150,1,correlation=3),event("gpu_memcpy","Memcpy HtoD",151,4,correlation=3,device=0,bytes=256),
        event("user_annotation","SFT31/gradient_validation_clip",180,5),event("user_annotation","SFT31/norm_all_reduce",185,5),
        event("user_annotation","SFT/optimizer",190,4),event("user_annotation","SFT31/final_sync",194,6)]
    with tempfile.TemporaryDirectory(prefix="replica_profile_parser_proof_") as temporary:
        art=Path(temporary);trace=art/"rank0.trace.json";(art/"rank0.boot.json").write_text(json.dumps({"pid":77}))
        raw=json.dumps({"baseTimeNanoseconds":1000000000000000000,"traceEvents":events}).encode();trace.write_bytes(raw)
        scope={"__file__":str(stream.OLD),"__name__":"tiny_actual_parser","PRIVATE":reader.PRIVATE}
        exec(compile(source,"<retained_current_source_parser>","exec"),scope);scope.update(ART=art,Trace=stream.Trace)
        row=scope["recover"](0,6)
        assert row["trace"]["sha256"]==hashlib.sha256(raw).hexdigest() and row["trace"]["bytes"]==len(raw)
        assert abs(row["GPU_compute_union_seconds"]-14e-6)<1e-12 and abs(row["GPU_NCCL_union_seconds"]-5e-6)<1e-12
        assert abs(row["GPU_copy_memset_union_seconds"]-4e-6)<1e-12 and abs(row["GPU_busy_union_seconds"]-23e-6)<1e-12
        assert row["direct_launch_source_metrics"]["SFT31/frozen_BF16_input_VJP"]["GPU_event_count"]==2
        assert row["direct_launch_source_metrics"]["SFT31/replica_nested_attention_grad"]["GPU_event_count"]==1
        assert row["source_labels"][0]["module_name"]=="projection"
        checks["actual_C_onepass_hash_same_rank_unions_private_kernel_correlation"]=True
        trace.write_bytes(raw.replace(b"update6/backward/call0",b"update5/backward/call0"))
        try:scope["recover"](0,6)
        except ValueError:pass
        else:raise AssertionError("Wrong update accepted")
        checks["actual_parser_wrong_update_rejects"]=True
        trace.write_bytes(b'{"traceEvents":[{"ph":')
        try:list(stream.Trace(trace))
        except ValueError:pass
        else:raise AssertionError("Incomplete trace accepted")
        checks["actual_stream_truncation_rejects"]=True
    owner=HERE/"sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py"
    native=HERE.parents[2]/"grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py"
    assert "ctx.spec, ctx.owner_generation = dict(spec), owner.generation" in owner.read_text() and 'ctx.spec["stem"]' in owner.read_text()
    assert "'stem': stem" in native.read_text()
    checks["stem_annotation_real_frozen_native_spec_and_ctx_save_contract"]=True
    assert not any(name=="torch" or name.startswith("torch.") for name in sys.modules)
    checks["no_framework_GPU_or_actual_trace_reads"]=True
    return dict(schema="replica32_trace_reader_source_proof_v1",checks=checks,all_checks_passed=all(checks.values()),CPU_seconds=time.monotonic()-began,
        actual_metadata_closure_verified=False,actual_trace_coverage_verified=False,synthetic_trace_only=True,
        qualification={key:False for key in ("numerical","pilot","performance","broader_quality","hardware_limit")})
if __name__=="__main__":
    if "--check" not in sys.argv:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
    else:
        result=check();path=HERE/(PREFIX+"proof-v1.json")
        with path.open("x") as stream:json.dump(result,stream,indent=2);stream.write("\n")
        print(json.dumps({"all_checks_passed":result["all_checks_passed"],"CPU_seconds":result["CPU_seconds"]}))
