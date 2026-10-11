"""Matched original serial contraction versus fused kernel; root-admitted only."""
import ast
import importlib.util
import math
from pathlib import Path
import statistics
import textwrap
import time
from types import ModuleType

HERE = Path(__file__).resolve().parent
POLICY = dict(relative_L2_max=0.0005,row_relative_L2_max=0.001,
    coordinate_error="2*gamma_(L+G+2)*sum_abs_products +64*FP32eps*referenceRMS +4*FP32tiny",
    gamma="n*eps/(1-n*eps)",finite_required=True,maximum_outliers=32,
    justification="Same represented BF16 operands: products fit FP32 significand; allow two FP32 contraction/summation orders with cancellation-conditioned absolute bounds. CUDA accumulation behavior and FP32 oracle certainty remain unverified.",
    FP32_oracle_error_certified=False,numerical_qualified=False)
LIMITS = dict(worker_seconds=90,queue_seconds=120,GPU_peak_reserved_bytes=4*1024**3,
    host_RAM_bytes=8*1024**3,timed_repeats=3,payload_bytes_max=1024**3,
    decision="Reject nonfinite/error outliers or clearly slower contractions before whole-policy integration.")


def candidate():
    path = HERE/"baseline32k-large-attention-fused-op-candidate-v1.py"
    spec = importlib.util.spec_from_file_location("private_matched_contraction_candidate",path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def serial_source():
    impl = candidate()
    source,_,_ = impl.native().sources()
    tree = ast.parse(source)
    methods = {n.name:n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)}
    functions = "\n".join(textwrap.indent(textwrap.dedent(ast.get_source_segment(source,methods[name])),"    ")
        for name in ("mm","product"))
    body = textwrap.indent(textwrap.dedent(impl.BEFORE),"    ")
    rendered = 'def serial(torch,ds_high,ds_low,p_high,p_low,qheads,inheads):\n' + \
        '    ledger = dict(backward_mm=0,FP32_output_mm=0,BF16_input_mm=0,KV_group_adds=0)\n' + \
        functions + '\n    groups = 8\n' + body + '    return groupk,groupv,ledger\n'
    ast.parse(rendered)
    return rendered


def native_serial(torch,dh,dl,ph,pl,q,g):
    module = ModuleType("private_actual_native_serial_KV_body")
    exec(compile(serial_source(),__file__+":native_serial","exec"),module.__dict__)
    return module.serial(torch,dh,dl,ph,pl,q,g)


def fp32_reference(torch,dh,dl,ph,pl,q,g):
    if any((torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)):
        raise ValueError("FP32 oracle excludes TF32/reduced reductions")
    dk=dv=ak=av=None
    for h in range(8):
        Q,G = q[h].float(),g[h].float()
        DH,DL,PH,PL = (x[h].float().transpose(0,1) for x in (dh,dl,ph,pl))
        rk = torch.mm(DH,Q)+torch.mm(DL,Q)
        rv = torch.mm(PH,G)+torch.mm(PL,G)
        bk = torch.mm(DH.abs(),Q.abs())+torch.mm(DL.abs(),Q.abs())
        bv = torch.mm(PH.abs(),G.abs())+torch.mm(PL.abs(),G.abs())
        if h == 0:
            dk,dv,ak,av = rk,rv,bk,bv
        else:
            dk,dv,ak,av = dk+rk,dv+rv,ak+bk,av+bv
    return dk,dv,ak,av


def errors(torch,observed,reference,envelope,length):
    if observed.shape != reference.shape or observed.dtype != torch.float32 or reference.dtype != torch.float32:
        raise ValueError("Same FP32 contraction output")
    eps,tiny = torch.finfo(torch.float32).eps,torch.finfo(torch.float32).tiny
    n = length+8+2
    gamma = n*eps/(1-n*eps)
    ref2=err2=0.0;finite=True;maximum=0.0
    for start in range(0,observed.shape[0],128):
        actual,ref = observed[start:start+128],reference[start:start+128]
        error = actual-ref
        finite &= bool(torch.isfinite(actual).all().item() and torch.isfinite(ref).all().item())
        ref2 += float(ref.square().sum().item());err2 += float(error.square().sum().item())
        maximum = max(maximum,float(error.abs().max().item()))
    finite &= math.isfinite(ref2) and math.isfinite(err2)
    rms=math.sqrt(ref2/reference.numel());floor=64*eps*rms+4*tiny
    coordinate_failures=row_failures=zero_nonzero=0;outliers=[]
    for start in range(0,observed.shape[0],128):
        actual,ref,bound = observed[start:start+128],reference[start:start+128],envelope[start:start+128]
        finite &= bool(torch.isfinite(bound).all().item())
        error = actual-ref
        allowance = 2*gamma*bound+floor
        failed = error.abs()>allowance
        coordinate_failures += int(failed.sum().item())
        row_failures += int((error.square().sum(-1).sqrt()>
            POLICY["row_relative_L2_max"]*ref.square().sum(-1).sqrt()+floor*math.sqrt(512)).sum().item())
        zero_nonzero += int(((ref == 0)&(actual != 0)).sum().item())
        if len(outliers)<32:
            for row,col in failed.nonzero()[:32-len(outliers)].tolist():
                outliers.append(dict(key=start+row,dimension=col,observed=float(actual[row,col].item()),
                    reference=float(ref[row,col].item()),allowance=float(allowance[row,col].item())))
    relative = math.sqrt(err2)/max(math.sqrt(ref2),tiny)
    return dict(finite=finite,relative_L2=relative,maximum_absolute_error=maximum,
        coordinate_failures=coordinate_failures,row_failures=row_failures,
        zero_reference_coordinate_nonzero=zero_nonzero,first32_outliers=outliers,
        diagnostic_screen_pass=finite and relative<=POLICY["relative_L2_max"] and not coordinate_failures and not row_failures,
        numerical_qualified=False,FP32_oracle_error_certified=False)


def run(torch,dh,dl,ph,pl,q,g,*,fixture_record,enabled=False,counter_evidence=None):
    if not enabled:
        raise RuntimeError("Explicit root admission and real native captured operands required")
    if (fixture_record.get("actual_original_VJP") is not True or fixture_record.get("groups") != 8
            or fixture_record.get("dim") != 512 or fixture_record.get("window") is not None
            or fixture_record.get("query_scale") != 1 or fixture_record.get("label") not in ("full256","tail")):
        raise ValueError("Actual unchanged original global packed-contraction fixture")
    if tuple(dh.shape) != (8,fixture_record["query_end"]-fixture_record["query_start"],fixture_record["key_end"]):
        raise ValueError("Same actual full/tail represented shape")
    impl = candidate()
    fused = impl.contraction(torch,impl.bind_kernel())
    times={};deadline=time.monotonic()+LIMITS["worker_seconds"]
    torch.cuda.reset_peak_memory_stats(dh.device)
    def timed(name,fn):
        if time.monotonic()>=deadline:
            raise TimeoutError("Bounded contraction operation")
        torch.cuda.synchronize(dh.device)
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record();start=time.perf_counter();value=fn();end.record();torch.cuda.synchronize(dh.device)
        times.setdefault(name,[]).append(dict(host_seconds=time.perf_counter()-start,CUDA_event_seconds=begin.elapsed_time(end)/1000))
        if torch.cuda.max_memory_reserved(dh.device)>LIMITS["GPU_peak_reserved_bytes"]:
            raise MemoryError("Four-GiB operation allocation cap")
        return value
    nk,nv,ledger = timed("native_numerical",lambda:native_serial(torch,dh,dl,ph,pl,q,g))
    ck,cv = timed("candidate_JIT_and_numerical",lambda:fused(dh,dl,ph,pl,q,g))
    rk,rv,ak,av = timed("FP32_reference_and_error_envelope",lambda:fp32_reference(torch,dh,dl,ph,pl,q,g))
    comparison={name:dict(native_to_FP32=errors(torch,native,ref,envelope,dh.shape[1]),
        candidate_to_FP32=errors(torch,new,ref,envelope,dh.shape[1]),
        native_candidate_exact_diagnostic=bool(torch.equal(native,new)))
        for name,native,new,ref,envelope in (("dK",nk,ck,rk,ak),("dV",nv,cv,rv,av))}
    passed=all(row[part]["diagnostic_screen_pass"] for row in comparison.values()
        for part in ("native_to_FP32","candidate_to_FP32"))
    del nk,nv,ck,cv,rk,rv,ak,av
    status="diagnostic_failed";speedup=None
    if passed:
        for repeat in range(LIMITS["timed_repeats"]):
            native = timed("native_timed",lambda:native_serial(torch,dh,dl,ph,pl,q,g));del native
            new = timed("candidate_timed",lambda:fused(dh,dl,ph,pl,q,g));del new
            if times["candidate_timed"][-1]["host_seconds"]>1.25*times["native_timed"][-1]["host_seconds"]:
                status="stop_clearly_slower";break
            status="provisional_contraction_screen_pass"
        speedup=statistics.median(x["host_seconds"] for x in times["native_timed"])/statistics.median(x["host_seconds"] for x in times["candidate_timed"])
    return dict(schema="baseline32k_large_fused_KV_contraction_result_v1",status=status,comparisons=comparison,
        fixture_record=fixture_record,policy=POLICY,limits=LIMITS,phase_times=times,
        native_actual_ledger=ledger,FP32_output=True,VJP_contraction_speedup_provisional=speedup,
        actual_instruction_or_counter_evidence=counter_evidence,tensor_core_instruction_use_verified=False,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(dh.device),numerical_qualified=False,
        pilot_quality_qualified=False,broader_quality_qualified=False,useful_MFU=None,
        scope="Only changed native global dK/dV contraction, same actual full/tail operands. No whole-attention/whole-model/600s gain.")


if __name__ == "__main__":
    print('{"default_off":true,"GPU_calls":0,"framework_imports":0,"real_native_fixture_and_root_admission_required":true}')
