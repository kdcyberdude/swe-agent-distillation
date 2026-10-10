"""Final scoped metadata closure; finite pass separately after lease release.

Reuse V1 complete archive hashes and V3/V4 successful runtime/controller checks.
Unknown route/overlap/fill observations never become finite-state predicates.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

H=Path(__file__).resolve().parent
PREFIX="sft31-current-P2P-two-buffer-prefetch-resume-20261010-"
V4=H/(PREFIX+"actual-readout-v4.py")
spec=importlib.util.spec_from_file_location("retained_prefetch_reader_V4",V4)
chain=importlib.util.module_from_spec(spec);spec.loader.exec_module(chain)
base=chain.prior.prior.base
RETAINED=dict(path=str(H/(PREFIX+"actual-readout-v4.json")),bytes=156554,
    sha256="ee4887ef12ffb085bc2213d8a9ef87fafb31f9e30fd862e781bb8a1e878492b7")
OUTPUT=H/(PREFIX+"actual-readout-v5.json")
FINITE=H/(PREFIX+"finite-readout-v5.json")

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--run",action="store_true")
    parser.add_argument("--finite",action="store_true");parser.add_argument("--leases-released",action="store_true")
    args=parser.parse_args()
    if not args.run and not args.finite:print('{"default_off":true,"payload_bytes":0,"GPU_calls":0}');return
    base.require(os.sched_getaffinity(0)=={45} and os.environ.get("CUDA_VISIBLE_DEVICES")==""
        and all(os.environ.get(k)=="1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"))
        and not sys.flags.optimize,"CPU45/math1/noCUDA/assertions")
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,)*2)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError("P2P readout180s")))
    signal.alarm(180);start=time.monotonic()
    runtime=chain.bind();meta=runtime.Metadata()
    if args.run:
        base.require(not args.finite and not OUTPUT.exists(),"One append-only metadata stage")
        result=meta.pinned(RETAINED)
        base.require(result["failure"]=={"type":"ValueError","message":"All30 directed physical P2P routes not proven by launcher metadata"}
            and result["source_archive_closure"]["passed"] and len(result["per_rank"])==6
            and result["two_buffer_prefetch"]["all6_issue_ledger_equal"]
            and result["physical_NCCL_channels"]["directed_pairs"]==10
            and result["tensor_reference_rawtrace_payload_bytes"]==0,"Only V4 route-observation overclaim blocked finite; retained runtime passed")
        admission=meta.read(H/(PREFIX+"root-actual-admission-v1.json"))
        for key in ("AP","MF"):
            meta.pinned(admission[key])
            base.require(result["source_archive_closure"][key]==admission[key],"Same actual AP/MF source and runtime cohort")
        result.pop("failure")
        result.update(status="CLOSED_FORWARD_P2P_PREFETCH_ADAM1_SOURCE_RUNTIME_PASS_FINITE_PENDING",
            runtime_metadata_closure_passed=True,retained_V4_runtime_controller_and_channel_evidence=RETAINED,
            new_source_archive_hash_bytes=0,actual_communication_overlap=None,
            direct_peer_capability_scope="Previously admitted capability eligibility is distinct from these10 observed NCCL routes; no new topology probe",
            reader_failure_history=[*result["reader_failure_history"],dict(version=4,
                cause="All30 observed channels incorrectly required; actual10 P2P/CUMEM edges retained and others unknown",payload_bytes=0)])
        result["physical_NCCL_channels"]["unobserved_pairs_scope"]="No channel entry establishes or rejects transport for the20 unobserved pairs. AsyncTrue is not physical routing evidence."
        history=[]
        for version in range(1,5):
            source=H/(PREFIX+f"actual-readout-v{version}.py")
            receipt=H/(PREFIX+f"actual-readout-v{version}.json")
            meta.read(source);meta.read(receipt)
            history.append(dict(reader=meta.pins[str(source)],failure_receipt=meta.pins[str(receipt)]))
        result.update(failed_reader_pins=history,reader_source_pin=dict(path=str(Path(__file__)),
            sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
            metadata_stage_logical_read_bytes=meta.bytes,metadata_stage_wall_seconds=time.monotonic()-start,
            metadata_stage_payload_bytes=0,metadata_stage_new_archive_hash_bytes=0,
            actual_metadata={**result["actual_metadata"],**meta.pins})
        pin=base.write_new(OUTPUT,result)
        print(json.dumps(dict(runtime_passed=True,finite_pending=True,readout=pin,
            logical_metadata_bytes=meta.bytes,new_archive_hash_bytes=0,payload_bytes=0,wall_seconds=time.monotonic()-start)))
    else:
        base.require(args.leases_released and OUTPUT.exists() and not FINITE.exists(),"Root-confirmed release before one finite payload pass")
        result=meta.read(OUTPUT)
        base.require(result["runtime_metadata_closure_passed"] and result["reader_source_pin"]["sha256"]==hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"Exact frozen successful metadata/reader source")
        for key in ("AP","MF"):meta.pinned(result["source_archive_closure"][key])
        finite=base.finite_pass(meta,meta.pins[str(OUTPUT)],result["qualification"])
        finite.update(status="CLOSED_FORWARD_P2P_PREFETCH_ADAM1_FINITE_INTERNAL_TERMINAL_JOIN_PASS_ALL_QUALIFICATION_HELD",
            CPU_seconds=time.monotonic()-start,logical_source_metadata_bytes=meta.bytes,
            peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            reader_source_pin=result["reader_source_pin"],new_archive_hash_bytes=0,
            actual_fill_policy_value=None,physical_routes_are_not_finite_state_predicates=True)
        pin=base.write_new(FINITE,finite)
        print(json.dumps(dict(finite_passed=True,logical_payload_bytes=finite["logical_payload_bytes"],
            logical_source_metadata_bytes=meta.bytes,wall_seconds=time.monotonic()-start,finite=pin,
            historical_hash_diagnostic=finite["historical_centered_Adam1_hash_diagnostic"])))
    signal.alarm(0)
    base.require(not any(name in sys.modules for name in ("torch","triton","numpy","safetensors","transformers","vllm")),"No framework imports")

if __name__=="__main__":main()
