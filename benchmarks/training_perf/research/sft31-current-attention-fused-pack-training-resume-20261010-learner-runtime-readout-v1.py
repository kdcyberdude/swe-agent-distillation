"""Default-off GF Adam1 closure: exact centered reader seams, compact export.

Preflight reads metadata only. Run hashes GF current/archive sources once, then
streams its351104240-byte retained terminal/state once after released leases.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
import types

H=Path(__file__).resolve().parent
PREFIX="sft31-current-attention-fused-pack-training-resume-20261010-"
JOB_LABEL="sft31_current_attention_generic_fused_pack_Adam1_resume_20261010_v1"
ROOT=H.parents[2]
JOB=ROOT/"benchmarks/results/training_perf/gpu_queue/jobs"/JOB_LABEL
ACTIVE=JOB/"worker/candidate"
OUTPUT=H/(PREFIX+"learner-runtime-readout-v1.json")
FINITE=H/(PREFIX+"learner-finite-readout-v1.json")
BASE=H/"sft31-current-P2P-two-buffer-prefetch-resume-20261010-actual-readout-v1.py"
BASE_SHA="25945ba2fcae63e17e96f4a2b36a5a67521872cc534a5984a0a1769529f72ef6"
RUNTIME=H/"sft31-current-attention-centered-BF16-training-resume-20261010-runtime-reader-v2.py"
RUNTIME_SHA="da9cf95e32d3f416c7f60b0aa50ce594dbfae516c7e85cbbcd2b891488e567a2"
AP_SHA="5baae1a57a38d289907c38e12da90555de2c17b19fd90e638e634ad9fa760f99"
MF_SHA="56f483432b6c6139242d62e1e6fe5deb21f040990112594f79a79799d651358c"

def require(ok,message):
    if not ok:raise ValueError(message)

def load_source(path,digest,name):
    raw=path.read_bytes();require(hashlib.sha256(raw).hexdigest()==digest,"Frozen reader/provider pin")
    module=types.ModuleType(name);module.__file__=str(path)
    exec(compile(raw,str(path),"exec"),module.__dict__)
    return module,raw

def bind():
    base,_=load_source(BASE,BASE_SHA,"exact_finite_stream_binding_only")
    base.ACTIVE=ACTIVE
    runtime,raw=load_source(RUNTIME,RUNTIME_SHA,"exact_centered_GF_metadata_binding")
    runtime.PREFIX,runtime.JOB_LABEL,runtime.PREP=PREFIX,JOB_LABEL,H/(PREFIX+"prepare-v1.json")
    runtime.COST={**runtime.COST,"CPU":45,"wall_seconds":120}
    runtime.helper.base.COST=runtime.COST
    tree=ast.parse(raw)
    source=ast.get_source_segment(raw.decode(),next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="close"))
    command='[str(ROOT / "benchmarks/.venv/bin/torchrun"),"--standalone","--nproc-per-node=6","--",str(HERE/(PREFIX+"worker-v1.py")),"--run","--plan",review["GPU_AP"]["path"],"--mode","candidate","--output","{output}"]'
    source=base.replace(source,[
        ('"centered_attention"}','"centered_attention","fused_attention"}'),
        ('and admission["actual_worker_admission_passed"] and admission["actual_pristine_historical_admission_passed"]\n            and admission["actual_queue_validation_passed"]',
         'and admission["passed"] and admission["qualification"] == "ALL_LEARNER_HELD"'),
        ('plan["held_commands"]["rank"]',command),
        ('CENTERED_BF16_ATTENTION_UPDATE1_COMPLETED_ALL_QUALIFICATION_HELD','GENERIC_FUSED_PACK_ATTENTION_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD'),
        ('CLOSED_CENTERED_BF16_ADAM1_METADATA_PASS_STATE_VALUES_UNKNOWN','CLOSED_GENERIC_FUSED_PACK_ADAM1_METADATA_PASS_STATE_VALUES_UNKNOWN')])
    exec(compile(source,__file__+":GF_exact_command_policy_inverse","exec"),runtime.__dict__)
    old_manual=runtime.manual_receipt
    def manual(attention,retention,rank):
        result=old_manual(attention,retention,rank)
        scope=attention["manual_attention_scopes"][0]
        pack,fused,fill=scope["packing_ledger"],scope["fused_ledger"],scope["fill_ledger"]
        require(pack["forward_pack_calls"]==pack["backward_pack_calls"]==6720
            and pack["forward_packed_elements"]==pack["backward_packed_elements"]>0
            and fused["launches"]==3360 and fused["elements"]*2==pack["backward_packed_elements"]
            and type(scope["incoming_fill"]) is bool and scope["final_fill"] is scope["incoming_fill"]
            and fill==dict(entries=360,completed=360,restored=360,incoming=[scope["incoming_fill"]]*360,secondary_errors=[]),
            "Actual6720/6720 packs,3360 fused launches,360 owned fill regions/restoration")
        return {**result,"packing_ledger":pack,"fused_ledger":fused,"incoming_fill":scope["incoming_fill"],
                "final_fill":scope["final_fill"],"fill_entries_completed_restored":360}
    runtime.manual_receipt=manual
    return base,runtime

def compact(path,result):
    body=json.dumps(result,separators=(',',':'),sort_keys=True,allow_nan=False)+'\n'
    require(len(body.encode())<=2*2**20,"Compact2MiB report cap")
    with path.open('x') as out:out.write(body)
    return dict(path=str(path),bytes=len(body.encode()),sha256=hashlib.sha256(body.encode()).hexdigest())

def close(base,runtime,meta,preflight):
    root=meta.read(H/(PREFIX+"root-actual-admission-v1.json"))
    require(root["passed"] and root["source_files"]==508 and root["AP"]["sha256"]==AP_SHA
            and root["MF"]["sha256"]==MF_SHA,"Exact actualGF AP508/MF509 admission")
    review=meta.pinned(root["review"]);require(review["source_review_passed"] and review["all_qualification_held"],"Root GF source review")
    old=meta.read(H/"sft31-current-attention-centered-BF16-training-resume-20261010-root-runtime-reader-review-v2.json")
    bound=dict(root_authorized_after_C0=True,GPU_AP=root["AP"],GPU_MF=root["MF"],
        GPU_source_admission=meta.pins[str(H/(PREFIX+"root-actual-admission-v1.json"))],lease_provider=old["lease_provider"])
    plan=meta.pinned(root["AP"]);manifest=meta.pinned(root["MF"])
    require(len(plan["source_sha256"])==508 and len(manifest["source_sha256"])==509
        and all(manifest["source_sha256"][p]==digest for p,digest in review["reviewed_source_sha256"].items()),"Explicit root-reviewed AP/MF source registry counts")
    if preflight:
        def no_source(*args):
            meta.source_pass=type("UnqualifiedPreflight",(),{"bytes":0})()
            return dict(passed=False,current_and_archived_sources_closed=False,source_count=509,scope="Metadata shape preflight only; source/archive hashes unperformed")
        runtime.source_close=no_source
    result=runtime.close(bound,meta)
    require(result["runtime_metadata_closure_passed"],"Actual GF C0/metadata closure")
    summary=meta.read(JOB/"worker/result.json")
    require(summary["generic_fused_pack_attention"] is True and summary["arm_receipts"][0]["command"]==meta.read(ACTIVE/"launch.json")["command"],"Exact executed worker/arm rank argv and GF variant")
    records=[meta.read(ACTIVE/f"centered-attention-update1-backward-rank{rank}.json")["manual_attention_scopes"][0] for rank in range(6)]
    controller=meta.read(ACTIVE/"all-rank-fused-pack-closure.json")
    require(controller["passed"] and controller["records"]==records,"Exact controller/all-six fused ledger closure")
    require(not any(r["stats"].get("two_buffer_prefetch") for r in [meta.read(ACTIVE/f"raw-resident-route-rank{i}.json") for i in range(6)]),"GF retains synchronous original single-layer raw route")
    result.update(schema="generic_fused_pack_Adam1_source_runtime_metadata_closure_v1",job_label=JOB_LABEL,
        GF_source_and_runtime_closure_passed=not preflight,packing_fusion_fill_all6_passed=True,
        actual_metadata=meta.pins,metadata_logical_read_bytes=meta.bytes,
        source_phase_logical_hash_read_bytes=meta.source_pass.bytes,
        tensor_reference_rawtrace_payload_bytes=0,qualification=runtime.QUALIFICATION,
        raw_cap_bytes_per_rank=3045998592,communication_overlap=None,
        reader_source_pin=dict(path=str(Path(__file__)),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        closed_utc=datetime.now(timezone.utc).isoformat(),framework_imports=0,GPU_calls=0)
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--run",action="store_true")
    parser.add_argument("--preflight",action="store_true");parser.add_argument("--leases-released",action="store_true")
    args=parser.parse_args()
    if not args.run and not args.preflight:print('{"default_off":true,"payload_bytes":0,"GPU_calls":0}');return
    require(not sys.flags.optimize and os.sched_getaffinity(0)=={45} and os.environ.get("CUDA_VISIBLE_DEVICES")==""
        and all(os.environ.get(k)=="1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")),"CPU45/math1/noCUDA")
    require(args.preflight or (args.leases_released and not OUTPUT.exists() and not FINITE.exists()),"Root-reviewed one pass after lease release")
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,)*2)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError("GF closure120s")));signal.alarm(120)
    start=time.monotonic();base,runtime=bind();meta=runtime.Metadata()
    result=close(base,runtime,meta,args.preflight)
    if args.preflight:
        # Prove finite source bindings/compact size before touching new GF bytes.
        scanner=meta.read(base.SCANNER,{"sha256":base.SCANNER_SHA})
        provider=meta.read(base.PROVIDER,{"sha256":base.PROVIDER_SHA})
        require('actual["scalar"] == 6' in provider and 'Nonnegative second moments:' in scanner,"Exact reused finite transforms")
        old=meta.read(H/"sft31-current-attention-centered-BF16-training-resume-20261010-finite-result-v1.json")
        body=json.dumps(old,separators=(',',':'),sort_keys=True,allow_nan=False)
        require(len(body.encode())<1800000,"Same220/880 geometry compact report leaves margin")
        require(sum(p.stat().st_size for p in [ACTIVE/"adapters.full.safetensors",*[ACTIVE/f"rank{i}.training-state.safetensors" for i in range(6)]])==351104240,"Current GF finite payload declared exact")
        print(json.dumps(dict(metadata_shape_preflight_passed=True,source_archive_qualified=False,new_payload_bytes=0,
            metadata_bytes=meta.bytes,wall_seconds=time.monotonic()-start,compact_prior_report_bytes=len(body.encode()))))
        signal.alarm(0);return
    result["wall_seconds"]=time.monotonic()-start
    runtime_pin=compact(OUTPUT,result)
    finite_start=time.monotonic()
    finite=base.finite_pass(meta,runtime_pin,result["qualification"])
    finite.update(schema="generic_fused_pack_Adam1_single_pass_tensor_integrity_v1",job_label=JOB_LABEL,
        CPU_seconds=time.monotonic()-finite_start,logical_source_metadata_bytes=meta.bytes,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        source_reader=result["reader_source_pin"],actual_source_runtime=runtime_pin)
    # Persist a bounded known outcome BEFORE attempting the larger full export.
    gate=dict(schema="GF_finite_return_compact_gate_v1",tensor_integrity_passed=True,full_tensor_report_exported=False,
        actual_productive_updates=1,logical_payload_bytes=finite["logical_payload_bytes"],single_full_payload_pass=True,
        all1320_Adam_step_scalars_exactly1=True,all_Adam_second_moments_nonnegative=True,
        terminal_matches_ordered_six_local_parameter_shards=True,actual_source_runtime=runtime_pin,
        terminal=finite["fresh_terminal"]["terminal"],rank_states=[r["terminal"] for r in finite["fresh_rank_states"]],
        qualification=result["qualification"],scope="Actual finite function return; full compact tensor report pending atomic replacement")
    compact(FINITE,gate)
    temporary=FINITE.with_suffix('.json.tmp')
    finite_pin=compact(temporary,finite)
    os.replace(temporary,FINITE);finite_pin["path"]=str(FINITE)
    signal.alarm(0)
    require(not any(name in sys.modules for name in ("torch","triton","numpy","transformers","safetensors","vllm")),"Framework-free closure")
    print(json.dumps(dict(runtime_passed=True,finite_passed=True,logical_payload_bytes=finite["logical_payload_bytes"],
        metadata_logical_bytes=meta.bytes,source_archive_logical_bytes=meta.source_pass.bytes,
        wall_seconds=time.monotonic()-start,runtime=runtime_pin,finite=finite_pin)))

if __name__=="__main__":main()
