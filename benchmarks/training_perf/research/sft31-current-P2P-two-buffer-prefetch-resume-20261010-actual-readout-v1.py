"""Authorized one CPU metadata/source/archive closure and one Adam1 finite pass."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import signal
import sys
import time
import types

H = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-two-buffer-prefetch-resume-20261010-"
JOB_LABEL = "sft31_current_forward_P2P_two_buffer_prefetch_Adam1_resume_20261010_v1"
ROOT = H.parents[2]
JOB = ROOT / "benchmarks/results/training_perf/gpu_queue/jobs" / JOB_LABEL
ACTIVE = JOB / "worker/candidate"
CAP = 3346366464
RUNTIME = H / "sft31-current-attention-centered-BF16-training-resume-20261010-runtime-reader-v2.py"
RUNTIME_SHA = "da9cf95e32d3f416c7f60b0aa50ce594dbfae516c7e85cbbcd2b891488e567a2"
SCANNER = H / "sft31-current-GPU-accum-full-update1-resume-20261010-tensor-integrity-reader-v1.py"
SCANNER_SHA = "1c35b6510a5131f763ea638953572ce247f6f37ffe63c84996c8f01872d9452b"
PROVIDER = H / "sft31-current-replica-original6-training-resume-20261010-runtime-reader-v2.py"
PROVIDER_SHA = "d15f8394ed1778241005d5c6c17dd237a6a8ef1ec7fc550fff79be98b0abf937"

def require(ok, message):
    if not ok: raise ValueError(message)

def replace(source, seams):
    original = source
    for before, after in seams:
        require(source.count(before) == 1, "Exact private reader seam: " + before[:80])
        source = source.replace(before, after, 1)
    inverse = source
    for before, after in reversed(seams):
        require(inverse.count(after) == 1, "Exact reader inverse")
        inverse = inverse.replace(after, before, 1)
    require(inverse == original, "Entire retained reader semantic inverse")
    return source

def prefetch_stats(raw, original_layer):
    layer = original_layer(raw)
    stats, record = raw["stats"], raw["stats"]["two_buffer_prefetch"]
    require(record["completed"] and record["cleanup_errors"] == [] and record["slots_released"]
            and not record["retention_required"] and record["slot_errors"] == 0
            and record["shared_FSDP_streams_verified"] and record["forward_only"]
            and record["cap_bytes_per_rank"] == CAP and not record["performance_qualified"], "Actual prefetched slots/guards safely retired")
    require(record["async_started"] == record["async_returned"] == record["Work_wait_started"] == record["Work_wait_returned"] == 118
            and record["represented_byte_checks_started"] == record["represented_byte_checks_returned"] == 237
            and stats["raw_gathers_started"] == stats["raw_gathers_returned"] == 237
            and stats["raw_peak_bytes"] == stats["final_raw_bytes_before_close"] == CAP,
            "Actual237gathers/237 represented-byte scalar checks/118 issuing-stream Work waits")
    ledger = record["issue_ledger"]
    require(len(ledger) == 237 and [r["ordinal"] for r in ledger] == list(range(237)), "Complete bounded issue ledger")
    expected = [(1,"forward",i,i, i != 0) for i in range(60)]
    expected += [(2,"backward",visit,layer,False) for visit,layer in enumerate(range(59,-1,-1)) if visit]
    expected += [(3,"forward",i,i,True) for i in range(1,60)]
    expected += [(4,"backward",visit,layer,False) for visit,layer in enumerate(range(59,-1,-1)) if visit]
    require([(r["phase_serial"],r["phase"],r["visit"],r["layer"],r["async"]) for r in ledger] == expected,
            "Exact warm/Adam1 forward/backward issue order and boundary byte reuse")
    epochs = [0,0]
    for row in ledger:
        require(row["generation"] == 0 and row["slot"] in (0,1)
                and row["bytes"] in (269402112,300367872) and row["shard_bytes"] * 6 == row["bytes"], "Original generation/layout/shard extents")
        epochs[row["slot"]] += 1
        require(row["slot_epoch"] == epochs[row["slot"]], "Monotonic slot write epochs")
    require(sum(r["async"] for r in ledger) == 118, "118 async/119 sync actual gathers")
    return {**layer, "async_gathers":118,"synchronous_gathers":119,"represented_byte_scalar_checks":237,
            "shared61_default_groups_and_four_internal_streams_guard_passed":True,
            "slot_epochs_at_close":epochs,"issue_ledger_sha256":hashlib.sha256(json.dumps(ledger,sort_keys=True,separators=(",",":")).encode()).hexdigest()}

def bind_runtime():
    raw = RUNTIME.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == RUNTIME_SHA, "Exact earned centered metadata reader")
    module = types.ModuleType("private_actual_prefetch_runtime_reader")
    module.__file__ = str(RUNTIME)
    exec(compile(raw,str(RUNTIME),"exec"),module.__dict__)
    module.COST = {**module.COST,"CPU":45,"wall_seconds":180}
    module.helper.base.COST = module.COST
    module.PREFIX, module.JOB_LABEL, module.PREP = PREFIX, JOB_LABEL, H/(PREFIX+"prepare-v1.json")
    layer_source = ast.get_source_segment(module.helper.Path(module.helper.__file__).read_text(),
        next(n for n in ast.parse(module.helper.Path(module.helper.__file__).read_text()).body
             if isinstance(n,ast.FunctionDef) and n.name=="validate_layer_stats"))
    layer_source = replace(layer_source,[("stats[\"owner_close_stream_sync_calls\"] == 1", "stats[\"owner_close_stream_sync_calls\"] == 3")])
    local = {**vars(module.helper),"CAP":CAP}
    exec(compile(layer_source,__file__+":two_slot_cleanup_counts","exec"),local)
    module.helper.validate_layer_stats = lambda raw: prefetch_stats(raw,local["validate_layer_stats"])
    source = ast.get_source_segment(raw.decode(),next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=="close"))
    source = replace(source,[
        ('"centered_attention"}', '"centered_attention","two_buffer_prefetch"}'),
        ('and admission["actual_worker_admission_passed"] and admission["actual_pristine_historical_admission_passed"]\n            and admission["actual_queue_validation_passed"]',
         'and admission["passed"] and admission["qualification"] == "ALL_HELD"'),
        ('CENTERED_BF16_ATTENTION_UPDATE1_COMPLETED_ALL_QUALIFICATION_HELD','FORWARD_P2P_PREFETCH_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD'),
        ('and ready["raw_owner_bytes"] == helper.LOCAL','and ready["raw_owner_bytes"] == CAP'),
        ('CLOSED_CENTERED_BF16_ADAM1_METADATA_PASS_STATE_VALUES_UNKNOWN','CLOSED_FORWARD_P2P_PREFETCH_ADAM1_METADATA_PASS_STATE_VALUES_UNKNOWN')])
    module.CAP = CAP
    exec(compile(source,__file__+":exact_private_runtime_inverse","exec"),module.__dict__)
    return module

def finite_pass(meta, closure_pin, qualification):
    raw = meta.read(PROVIDER,{"sha256":PROVIDER_SHA})
    provider = types.ModuleType("exact_original_finite_provider")
    provider.__file__ = str(PROVIDER)
    exec(compile(raw,str(PROVIDER),"exec"),provider.__dict__)
    scanner = meta.read(SCANNER,{"sha256":SCANNER_SHA})
    tree = ast.parse(raw)
    functions = {n.name:ast.get_source_segment(raw,n) for n in tree.body if isinstance(n,ast.FunctionDef)}
    step = replace(functions["validate_state"], [('actual["scalar"] == 6','actual["scalar"] == 1')])
    old = '                nonfinite += sum((value & mask) == mask for value in words)'
    new = old + '\n                if name.endswith("_exp_avg_sq"):\n                    sign = 1 << (8 * width - 1)\n                    require(all(not (word & sign) or (word & (sign - 1)) == 0 for word in words), "Nonnegative second moments: " + name)'
    stream = replace(functions["stream_file"],[(old,new)])
    suffixes = [node.value.right.value for node in ast.walk(ast.parse(scanner))
                if isinstance(node,ast.Assign) and isinstance(node.value,ast.BinOp)
                and isinstance(node.value.left,ast.Name) and node.value.left.id=="old"
                and isinstance(node.value.right,ast.Constant) and isinstance(node.value.right.value,str)]
    require(new[len(old):] in suffixes, "Exact reused nonnegative-second-moment scanner operation")
    namespace = dict(vars(provider))
    exec(compile(step+"\n\n"+stream,__file__+":unchanged_step1_finite_semantics","exec"),namespace)
    budget = provider.Budget(source=32*2**20,payload=351104240)
    files = [ACTIVE/"adapters.full.safetensors"]+[ACTIVE/f"rank{rank}.training-state.safetensors" for rank in range(6)]
    stats = [provider.stat_tuple(path) for path in files]
    require([s[2] for s in stats] == [87681600]+[46279480]*5+[32025240], "Exact declared351104240-byte current Adam1 payload")
    terminal = namespace["stream_file"](files[0],budget)
    geometry = {name:item["shape"] for name,item in terminal["tensors"].items()}
    require(terminal["tensor_count"] == 220 and all(t["dtype"] == "BF16" for t in terminal["tensors"].values()), "Full220 BF16 terminal")
    joined = {name:hashlib.sha256() for name in geometry}
    states, metadata_pins, names = [], [], None
    for rank,path in enumerate(files[1:]):
        metadata = meta.read(path.with_suffix(".json"))
        metadata_pins.append(meta.pins[str(path.with_suffix(".json"))])
        if names is None: names = metadata["parameter_names"]
        require(set(names) == set(geometry), "Exact terminal/state parameter join")
        state = namespace["stream_file"](path,budget,{f"parameter_{i}":joined[name] for i,name in enumerate(names)})
        namespace["validate_state"](state,metadata,names,geometry,rank)
        states.append(state)
    require(budget.payload_bytes == 351104240 and all(provider.stat_tuple(p) == s for p,s in zip(files,stats)), "Single complete stable payload pass")
    require(all(joined[name].hexdigest() == terminal["tensors"][name]["represented_sha256"] for name in names), "Ordered six-shard terminal byte correspondence")
    prior = meta.read(H/"sft31-current-attention-centered-BF16-training-resume-20261010-finite-result-v1.json")
    diagnostic = dict(prior_finite_pin=meta.pins[str(H/"sft31-current-attention-centered-BF16-training-resume-20261010-finite-result-v1.json")],
        full_terminal_file_SHA_equal=terminal["terminal"]["sha256"] == prior["fresh_terminal"]["terminal"]["sha256"],
        six_state_file_SHA_equal=[state["terminal"]["sha256"] == old_state["terminal"]["sha256"] for state,old_state in zip(states,prior["fresh_rank_states"])],
        scope="Metadata-only historical exact hashes; differences do not disqualify arithmetic or establish gradient accuracy")
    return dict(schema="forward_P2P_prefetch_Adam1_single_pass_tensor_integrity_v1",job_label=JOB_LABEL,
        tensor_integrity_passed=True,actual_productive_updates=1,metadata_closure=closure_pin,
        fresh_terminal=terminal,fresh_rank_states=states,metadata_pins=metadata_pins,
        all1320_Adam_step_scalars_exactly1=True,all_Adam_second_moments_nonnegative=True,
        terminal_matches_ordered_six_local_parameter_shards=True,single_full_payload_pass=True,
        logical_payload_bytes=budget.payload_bytes,historical_centered_Adam1_hash_diagnostic=diagnostic,
        qualification=qualification,GPU_calls=0,framework_imports=0,
        scope="Finite/scalar/internal terminal-shard integrity only; all accuracy, quality, controlled gain and sustained qualification held")

def write_new(path, result):
    body = json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n"
    require(len(body.encode()) <= 2*2**20,"2MiB report cap")
    with path.open("x") as out: out.write(body)
    return dict(path=str(path),bytes=len(body.encode()),sha256=hashlib.sha256(body.encode()).hexdigest())

def main():
    parser = argparse.ArgumentParser();parser.add_argument("--run",action="store_true")
    parser.add_argument("--leases-released",action="store_true")
    args = parser.parse_args()
    if not args.run: print('{"default_off":true,"payload_bytes":0,"GPU_calls":0}');return
    require(args.leases_released and os.sched_getaffinity(0)=={45} and os.environ.get("CUDA_VISIBLE_DEVICES")==""
            and all(os.environ.get(k)=="1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")),"Root-confirmed released leases and CPU45/math1/noCUDA")
    require(not sys.flags.optimize,"Assertions enabled")
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,)*2)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError("P2P readout180s")))
    signal.alarm(180);began=time.monotonic()
    runtime=bind_runtime();meta=runtime.Metadata()
    root=meta.read(H/(PREFIX+"root-actual-admission-v1.json"))
    review=meta.pinned(root["review"])
    old_review=meta.read(H/"sft31-current-attention-centered-BF16-training-resume-20261010-root-runtime-reader-review-v2.json")
    require(root["passed"] and review["source_review_passed"] and review["all_qualification_held"],"Exact root admission/source review")
    for path,digest in review["reviewed_source_sha256"].items():
        require(root["review"]["path"] != path,"Review cannot review itself")
    bound = dict(root_authorized_after_C0=True,GPU_AP=root["AP"],GPU_MF=root["MF"],
                 GPU_source_admission=meta.pins[str(H/(PREFIX+"root-actual-admission-v1.json"))],lease_provider=old_review["lease_provider"])
    result = {}
    try:
        result=runtime.close(bound,meta)
        require(result["runtime_metadata_closure_passed"],"Actual C0/source/runtime closure failed")
        manifest=meta.pinned(root["MF"])
        require(all(manifest["source_sha256"][p] == digest for p,digest in review["reviewed_source_sha256"].items()),"Root-reviewed executable pins in actual MF")
        rows=[meta.read(ACTIVE/f"raw-resident-route-rank{rank}.json") for rank in range(6)]
        records=[row["stats"]["two_buffer_prefetch"] for row in rows]
        require(all(row["rank"] == rank for rank,row in enumerate(rows))
                and all(record["issue_ledger"] == records[0]["issue_ledger"] for record in records),"Allsix matching raw issue ledger")
        controller=meta.read(JOB/"worker/all-rank-prefetch-closure.json")
        require(controller["passed"] and controller["raw_issue_ledger_matches"] and controller["records"] == records,"Controller/allrank closure exact join")
        log=ACTIVE/"launcher.log"; before=log.stat();require(before.st_size<=16*2**20,"Bounded new NCCL log")
        logdata=log.read_bytes();require(log.stat()==before,"Stable new launcher log")
        lines=[line for line in logdata.decode(errors="replace").splitlines() if "via P2P/" in line]
        channels=[]
        for line in lines:
            match=re.search(r"Channel\s+(\d+)(?:/\d+)?\s*:\s*(\d+)\[.*?\]\s*->\s*(\d+)\[.*?\]\s*via\s+(P2P/\S+)",line)
            if match:channels.append(dict(channel=int(match[1]),source_rank=int(match[2]),target_rank=int(match[3]),route=match[4]))
        pairs={(r["source_rank"],r["target_rank"]) for r in channels}
        result.update(two_buffer_prefetch={"all6_issue_ledger_equal":True,"issue_ledger":records[0]["issue_ledger"],
                      "per_rank_counts":[{k:v for k,v in r.items() if k!="issue_ledger"} for r in records]},
            physical_NCCL_channels=dict(log_pin=dict(path=str(log),bytes=len(logdata),sha256=hashlib.sha256(logdata).hexdigest()),
                directed_pairs=len(pairs),expected_directed_pairs=30,all30_direct_peer_pairs_observed=pairs=={(a,b) for a in range(6) for b in range(6) if a!=b},
                routes=sorted({r["route"] for r in channels}),channels=channels,
                scope="NCCL channel route log evidence; does not establish achieved overlap or dedicated raw-collective routing"),
            NCCL_log_logical_read_bytes=len(logdata),actual_fill_policy_value=None,fill_policy_restoration_readback=None,
            fill_policy_source_scope="No EF integration or fill-policy mutation in owned P2P sources; five strict flags restored, fill value was not separately captured")
        require(result["physical_NCCL_channels"]["all30_direct_peer_pairs_observed"],"All30 directed physical P2P routes not proven by launcher metadata")
    except BaseException as error:
        result.update(status="FORWARD_P2P_PREFETCH_ADAM1_READOUT_HELD",runtime_metadata_closure_passed=False,
                      failure=dict(type=type(error).__name__,message=str(error)[:4096]))
    result.update(schema="forward_P2P_prefetch_Adam1_metadata_closure_v1",job_label=JOB_LABEL,
        closed_utc=datetime.now(timezone.utc).isoformat(),qualification=runtime.QUALIFICATION,
        actual_metadata=meta.pins,metadata_logical_read_bytes=meta.bytes,
        source_phase_logical_hash_read_bytes=meta.source_pass.bytes if hasattr(meta,"source_pass") else 0,
        tensor_reference_rawtrace_payload_bytes=0,framework_imports=0,GPU_calls=0,
        wall_seconds=time.monotonic()-began,reader_source_pin=dict(path=str(Path(__file__)),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    closure_pin=write_new(H/(PREFIX+"actual-readout-v1.json"),result)
    finite=dict(tensor_integrity_passed=False,logical_payload_bytes=0,qualification=runtime.QUALIFICATION)
    if result["runtime_metadata_closure_passed"]:
        finite_began=time.monotonic()
        try:finite=finite_pass(meta,closure_pin,runtime.QUALIFICATION)
        except BaseException as error:
            finite.update(status="P2P_ADAM1_FINITE_HELD",failure=dict(type=type(error).__name__,message=str(error)[:4096]))
        finite["CPU_seconds"]=time.monotonic()-finite_began
    finite.update(actual_readout=closure_pin,whole_reader_wall_seconds=time.monotonic()-began,
                  peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    finite_pin=write_new(H/(PREFIX+"finite-readout-v1.json"),finite)
    signal.alarm(0)
    print(json.dumps(dict(runtime_passed=result["runtime_metadata_closure_passed"],finite_passed=finite["tensor_integrity_passed"],
        logical_source_metadata_bytes=meta.bytes+(meta.source_pass.bytes if hasattr(meta,"source_pass") else 0)+result.get("NCCL_log_logical_read_bytes",0),
        logical_payload_bytes=finite["logical_payload_bytes"],wall_seconds=time.monotonic()-began,
        runtime=closure_pin,finite=finite_pin)))
    if not result["runtime_metadata_closure_passed"] or not finite["tensor_integrity_passed"]:raise SystemExit(1)

if __name__=="__main__": main()
