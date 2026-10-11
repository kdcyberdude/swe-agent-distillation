"""Build a held matched-contraction manifest from an actually closed capture.

Metadata/stat only. Root later hashes/loads actual operands and admits execution.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    if not path.is_absolute() or not path.is_file() or path.stat().st_size > 1024**2:
        raise ValueError("Compact actual capture/closure metadata")
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-manifest",type=Path,required=True)
    parser.add_argument("--capture-sha256",required=True)
    parser.add_argument("--capture-plan",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    manifest=read(args.capture_manifest)
    if sha(args.capture_manifest)!=args.capture_sha256:
        raise ValueError("Earned actual capture manifest identity")
    summary_path=args.capture_manifest.parent.parent/"summary.json"
    summary,plan=read(summary_path),read(args.capture_plan)
    if (summary.get("passed") is not True or summary.get("trainer_exit_code")!=0 or
            summary.get("updates")!=1 or any(code!=0 for code in summary.get("collector_exit_codes",{}).values())):
        raise ValueError("Closed original warmup/reset/one-update/drain/cleanup required")
    if (plan.get("default_off") is not False or plan.get("dispatch_allowed") is not True or
            manifest["root_attempt"]!=plan["root_admission"]["attempt_id"] or
            manifest["source_sha256"]!=plan["source_sha256"] or
            manifest["checkpoint_identity"]!=plan["checkpoint_identity"]):
        raise ValueError("Actual source/weight/current-input admitted capture join")
    witness=summary["observer"][2]["attention_fixture"]
    if witness["path"]!=str(args.capture_manifest) or witness["sha256"]!=args.capture_sha256 or witness["original_native_cleanup_verified"] is not True:
        raise ValueError("Original controller earned native fixture-byte/cleanup witness")
    records=manifest["records"]
    if len(records)!=2 or {r["label"] for r in records}!={"full256","tail"} or manifest["payload_bytes"]>1024**3:
        raise ValueError("Both actual full/tail contractions within1GiB")
    payloads={};stats={};size=0
    for row in records:
        if (row["actual_original_VJP"] is not True or row["total_tokens"]!=32212 or row["layer_idx"]!=59
                or row["query_head_range"]!=[24,32] or row["query_scale"]!=1 or row["window"] is not None):
            raise ValueError("Unchanged real global G8/D512 native VJP fixture")
        for item in row["tensors"].values():
            path=Path(item["path"]);stat=path.stat()
            if path.parent!=args.capture_manifest.parent or path.is_symlink() or stat.st_size!=item["bytes"]:
                raise ValueError("Unchanged retained operand payload scope")
            payloads[str(path)]=item["sha256"]
            stats[str(path)]=[stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns]
            size+=stat.st_size
    if size!=manifest["payload_bytes"] or size!=witness["payload_bytes"]:
        raise ValueError("Exact retained payload bytes")
    path=HERE/"baseline32k-large-attention-fused-op-contraction-v1.py"
    spec=importlib.util.spec_from_file_location("private_held_contraction_contract",path)
    operation=importlib.util.module_from_spec(spec);spec.loader.exec_module(operation)
    worker_path=HERE/"baseline32k-large-attention-fused-op-numerical-worker-v1.py"
    spec=importlib.util.spec_from_file_location("private_numerical_protected_scope",worker_path)
    worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    for row in records:worker.validate_record(row)
    references=[args.capture_manifest,summary_path,args.capture_plan,Path(__file__).resolve()]
    references += [HERE/("baseline32k-large-attention-fused-op-"+name) for name in (
        "numerical-worker-v1.py","numerical-controller-v1.py","numerical-CPUproof-v1.py")]
    references += [HERE/name for name in ("pm_sft_pcie_controller_v1.py","pm_sft_pcie_nvml_v1.py")]
    references += [HERE.parent/"gpu_queue.py"]
    proof_path=HERE/"baseline32k-large-attention-fused-op-numerical-CPUproof-v1.json"
    proof=read(proof_path)
    if proof["passed"] is not True or proof["GPU_calls"]!=0 or proof["framework_imports"]!=0:
        raise ValueError("Earned CPU source/interface proof required; no numerical qualification")
    if any(sha(Path(p))!=digest for p,digest in proof["source_sha256"].items()):
        raise ValueError("Source-only interface proof no longer describes these exact files")
    prepared=dict(schema="baseline32k_large_fused_KV_numerical_PREP_v1",default_off=True,dispatch_allowed=False,
        job_label="baseline32k-large-attention-fused-op-numerical-AD102-v1",reserved_gpus=list(range(6)),
        GPU_UUIDs=plan["GPU_UUIDs"],active_compute_physical_gpu=2,physical6_excluded=True,
        fixture_manifest={"path":str(args.capture_manifest),"sha256":args.capture_sha256},fixture_records=records,
        capture_root_admission=plan["root_admission"],checkpoint_identity=manifest["checkpoint_identity"],
        original_input_source=manifest["input_source"],original_input_source_sha256=manifest["input_source_sha256"],
        source_sha256={**plan["source_sha256"],**{str(p):sha(p) for p in references}},
        fixture_payload_sha256=payloads,fixture_stable_stat=stats,payload_bytes=size,
        operation_callable="baseline32k-large-attention-fused-op-contraction-v1.py:run",
        policy=operation.POLICY,cost=operation.LIMITS,execution=worker.EXECUTION,timeout_seconds=120,
        source_proof={str(proof_path):sha(proof_path)},
        payloads_independently_read_or_hashed_in_this_preparation=False,
        root_actual_source_lease_payload_hash_and_CUDA_admission_required=True,
        next_scope="One AD102 matched native32mm versus fused contraction on both full256 and natural tail. GB202 is a later separate architecture cohort if promising.",
        actual_tensor_core_instructions=None,numerical_qualified=False,pilot_quality_qualified=False,
        broader_quality_qualified=False,whole_attention_FW_VJP_qualified=False,useful_MFU=None,
        training_speedup=None,physics_limit_claim=False)
    # Protected metadata validation only. No authority, fixture payload or GPU is created.
    worker.validate_plan(prepared,dict(prepared,default_off=False,dispatch_allowed=True,
        root_admission=dict(review={},attempt_id="0"*32,admitted=True)))
    if not args.output.is_absolute() or args.output.parent!=HERE:
        raise ValueError("Append-only local held PREP destination")
    with args.output.open("x") as handle:json.dump(prepared,handle,separators=(",",":"));handle.write("\n")
    print(json.dumps({"prepared":str(args.output),"sha256":sha(args.output),"payload_bytes":size,"GPU_calls":0}))


if __name__=="__main__":main()
