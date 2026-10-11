"""Prepare source-pinned capture and operation contracts; never admit or run."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = "baseline32k-large-attention-fused-op-"


def read(path):
    if path.stat().st_size > 1024**2:
        raise ValueError("Compact preparation evidence only")
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(suffix):
    path = HERE/(PREFIX+suffix+"-v1.py")
    spec = importlib.util.spec_from_file_location("private_prepare_fused_"+suffix,path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def write(path,value):
    with path.open("x") as handle:
        json.dump(value,handle,separators=(",",":"));handle.write("\n")


def main():
    worker,operation,whole = (load(x) for x in ("capture-worker","contraction","runner"))
    original_path=worker.base.PREP
    original=read(original_path)
    proof_paths=[HERE/(PREFIX+x+"-v1.json") for x in ("CPUproof","capture-CPUproof")]
    proofs=[read(p) for p in proof_paths]
    if not all(p["passed"] and p["GPU_calls"]==0 and p["framework_imports"]==0 for p in proofs):
        raise ValueError("Earned source-only checks")
    names=("candidate","runner","CPUproof","capture","capture-worker","capture-controller","contraction","capture-CPUproof","PREP-build")
    paths=[HERE/(PREFIX+x+"-v1.py") for x in names]+proof_paths+[original_path,whole.REFERENCE]
    additional={str(p):sha(p) for p in paths}
    for proof in proofs:
        for name,digest in proof["source_sha256"].items():
            if additional.get(name)!=digest:
                raise ValueError("Source changed after actual CPU proof: "+name)
    closure={**original["source_sha256"],**additional}
    prepared=dict(original,schema="baseline32k_large_native_attention_fixture_capture_PREP_v1",
        job_label="baseline32k-large-attention-fused-op-capture-v1",source_sha256=closure,
        fixture_capture=worker.capture_source.TARGET)
    prepared["budget_basis"]=dict(original["budget_basis"],
        decision="Retain two actual native warmup contractions, then complete unchanged reset/one Adam/drain/cleanup. Capture timing is unqualified.",
        captured_payload_bytes_estimate=proofs[1]["estimated_payload_bytes"],
        capture_disk_headroom_bytes=8*1024**3,capture_incremental_host_bytes_max=256*1024**2,
        native_host_128GiB_budget_unchanged=True,operation_host_RAM_bytes_max=8*1024**3)
    prepared["dispatch_hold_reasons"]=[
        "Root must independently verify complete source/lease/current checkpoint/input contract and fresh admission before dispatch",
        "No real packed fixture exists yet; source proof is not CUDA or model-quality qualification",
        "Native one-update capacity workload retained; capture CPU copies/serialization make this an unqualified timing cohort"]
    prepared["source_proof"]={str(p):sha(p) for p in proof_paths}
    worker.validate_plan(prepared,dict(prepared,default_off=False,dispatch_allowed=True,
        root_admission={"review":{"path":"RAM_ONLY_NOT_AN_AUTHORITY","sha256":"0"*64},"attempt_id":"1"*32,"admitted":True}))
    capture_path=HERE/(PREFIX+"capture-PREP-v1.json")
    write(capture_path,prepared)
    plan=dict(schema="baseline32k_large_fused_attention_operation_PREP_v1",created_UTC=datetime.now(timezone.utc).isoformat(),
        default_off=True,dispatch_allowed=False,source_sha256=closure,capture_PREP={"path":str(capture_path),"sha256":sha(capture_path)},
        highest_value_safe_boundary="Global G8/D512 dual dK+dV accumulation over actual native query256/full/Ttail planes; source retains current FW/dQ/local.",
        kernel=dict(output_tile=[64,64],reduction_tile=32,num_warps=8,head_order="ascending0..7",
            high_low_products="separate BF16-input/FP32-output products, separate RN sum",output_ownership="one CTA per key/dimension tile, no atomics",
            CUDA_compiled=False,tensor_core_instruction_use_verified=False,actual_register_spilling_unknown=True),
        arithmetic_contract="Current approximate ideal-attention VJP with candidate FP32 P. No derivative of BF16 quantization is claimed.",
        contraction_policy=operation.POLICY,contraction_limits=operation.LIMITS,
        whole_attention_policy=whole.POLICY,whole_attention_limits=whole.LIMITS,
        qualification=dict(source_checked=True,actual_fixture=False,CUDA_compiled=False,numerical=False,pilot_quality=False,broader_quality=False),
        blocked_by=["Root-admitted native capture/cleanup and actual represented fixture hashes",
            "Root-admitted controlled matched contraction operation; new CUDA compile and FP32-reference outliers",
            "Whole-attention FW/VJP requires real complete Q32/KV4/inputVJP fixture; Q8/KV1 rejected by current validator"],
        native_call_accounting=dict(per_global_query_KV_group={"mm":32,"dual_FP32_adds":16,"head_FP32_adds":14},
            replacement_fused_kernel_calls=1,global_groups_per_update=5040,
            current_three_FW_plus_VJP_mm_perGPU=764400,candidate_remaining_mm_perGPU=603120,
            candidate_added_fused_calls_perGPU=5040,removed_source_FP32_add_calls_perGPU=151200,
            actual_CUDA_launch_count_or_attention_fraction=None),
        timing="Actual operation host/CUDA-event duration, JIT separately; only matching fixture/architecture/allocator cohorts. No training speedup inferred.",
        useful_MFU=None,physics_limit_claim=False,no_FP64_CUDA=True,
        prior_CPU_failure_retained={"phase":"actual public capture metadata callback construction","exit_code":1,
            "first_cause":"NameError: require is not defined","cause":"Decorated context manager globals belonged to contextlib",
            "new_source_fix":"inspect.unwrap(original).__globals__","GPU_calls":0,"later_actual_source_proof_passed":True})
    operation_path=HERE/(PREFIX+"PREP-v1.json")
    write(operation_path,plan)
    print(json.dumps({"capture_PREP":str(capture_path),"capture_sha256":sha(capture_path),
        "operation_PREP":str(operation_path),"operation_sha256":sha(operation_path),"sources":len(closure),
        "fixture_bytes":proofs[1]["estimated_payload_bytes"],"GPU_calls":0}))


if __name__=="__main__":main()
