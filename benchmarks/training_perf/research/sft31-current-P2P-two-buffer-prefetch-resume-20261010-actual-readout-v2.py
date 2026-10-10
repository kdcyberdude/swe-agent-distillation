"""Exact executed-rank command correction; reuse retained V1 complete hash phase.

Root authorized this successor after V1's reader-only KeyError, payload0. The GPU
C0 success is separate. No historical/archive hash phase or tensor pass repeats.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

H = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-two-buffer-prefetch-resume-20261010-"
V1 = H/(PREFIX+"actual-readout-v1.py")
FAILURE = dict(path=str(H/(PREFIX+"actual-readout-v1.json")),bytes=7546,
               sha256="03e380a31c677d942c6af0ca5870e9680cbaecbc4829b103df907ddbe2f9f53f")
spec=importlib.util.spec_from_file_location("retained_prefetch_actual_reader_V1",V1)
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
original_replace=base.replace
original_bind=base.bind_runtime
COMMAND = '[str(ROOT / "benchmarks/.venv/bin/torchrun"),"--standalone","--nproc-per-node=6","--",str(HERE/(PREFIX+"worker-v1.py")),"--run","--plan",review["GPU_AP"]["path"],"--mode","candidate","--output","{output}"]'

def replace(source,seams):
    is_close = 'def close(review, meta):' in source
    output = original_replace(source,seams)
    if is_close:
        output = original_replace(output, [('plan["held_commands"]["rank"]',COMMAND)])
    return output

def reuse_source_phase(review,meta,plan,manifest,job,receipt):
    failure=meta.pinned(FAILURE)
    base.require(failure["failure"] == {"type":"KeyError","message":"'rank'"}
                 and failure["tensor_reference_rawtrace_payload_bytes"] == 0
                 and failure["source_phase_logical_hash_read_bytes"] == 69309406,
                 "Pinned V1 failure happened after complete unique source/archive phase, before payload")
    for key in ("GPU_AP","GPU_MF"):
        base.require(failure["actual_metadata"][review[key]["path"]] == review[key],"Exact same immutable actual AP/MF")
    base.require(failure["reader_source_pin"]["sha256"] == hashlib.sha256(V1.read_bytes()).hexdigest(),"Exact retained V1 hash-phase implementation")
    base.require(str(job/"worker/candidate/result.json") in failure["actual_metadata"]
                 and receipt["exit_code"]==0 and len(manifest["source_sha256"])==432,
                 "Reached metadata after source_close returned; actual GPU C0 success remains separate")
    meta.source_pass=type("RetainedSourcePhase",(),{"bytes":0})()
    return dict(schema="P2P_current_archive_source_phase_reused_from_failed_reader_V1",passed=True,
        job_label=plan["job_label"],AP=review["GPU_AP"],MF=review["GPU_MF"],source_count=432,
        current_and_archived_sources_closed=True,current_bytes=None,archive_bytes=None,
        logical_hash_read_bytes=69309406,new_source_archive_hash_bytes=0,retained_V1_failure=FAILURE,
        source_registry_sha256=hashlib.sha256(json.dumps(manifest["source_sha256"],sort_keys=True,separators=(",",":")).encode()).hexdigest(),
        scope="Root-authorized reuse of completed V1 current/archive phase; V1 code returned source_close before rank-command KeyError. No second source/archive scan; per-file pin list was not retained by failed V1.")

def bind():
    module=original_bind()
    module.source_close=reuse_source_phase
    return module

base.replace=replace
base.bind_runtime=bind
source=V1.read_text()
tree=base.ast.parse(source)
main_source=base.ast.get_source_segment(source,next(n for n in tree.body if isinstance(n,base.ast.FunctionDef) and n.name=="main"))
main_source=original_replace(main_source,[('actual-readout-v1.json','actual-readout-v2.json'),('finite-readout-v1.json','finite-readout-v2.json')])
namespace={**vars(base),"__file__":str(Path(__file__).resolve()),"bind_runtime":bind}
exec(compile(main_source,__file__+":same_single_pass_main","exec"),namespace)

if __name__=="__main__":namespace["main"]()
