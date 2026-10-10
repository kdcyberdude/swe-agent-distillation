"""Focused map-union/default-off control; no model preflight or library reads."""
import ast
import copy
import contextlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent
PREFIX='grpo31-current-boot-startup-authority-resume-20261011-'


def main():
    started=time.monotonic()
    assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    path=HERE/(PREFIX+'helper-v2.py')
    ns=dict(__name__='_focused_current_authority',__file__=str(path))
    exec(compile(path.read_bytes(),str(path),'exec'),ns)
    prior=ns['load'](ns['PRIOR'],ns['PRIOR_SHA'])
    raw,diagref=prior.metadata(ns['DIAGNOSTIC'],ns['DIAGNOSTIC_SHA']);diag=json.loads(raw)
    sources=diag['source_sha256'];assert len(sources)==277
    inherited=json.loads((HERE/'grpo31-private-actor-megakernel-startup-resume-20261011-preparation-v1.json').read_bytes())['source_sha256']
    manifest=dict(source_sha256=copy.deepcopy(inherited),protected_original_recipe={'TP':1,'PP':1,'timeout':4500,'objective':'original_BASE'},private_actor_startup={'held':True})
    result=ns['current_source_union'](manifest,sources)
    assert manifest['source_sha256']==inherited and result['protected_original_recipe']==manifest['protected_original_recipe']
    assert all(result['source_sha256'][key]==digest for key,digest in sources.items())
    assert len(set(sources)-set(inherited))==9
    negatives=0
    for key in list(inherited)[:3]:
        bad=copy.deepcopy(manifest);bad['source_sha256'][key]='0'*64
        try:ns['current_source_union'](bad,sources)
        except ValueError:negatives+=1
        else:raise AssertionError('Conflict must fail')
    # Execute the unchanged original preflight require statement, retaining
    # the old incomplete map as a negative without entering model preflight.
    assembly=ns['load'](ns['ASSEMBLY'],ns['ASSEMBLY_SHA'])
    original=assembly.source(assembly.DIAGNOSTIC)
    preflight=next(n for n in ast.parse(original).body if isinstance(n,ast.FunctionDef) and n.name=='preflight')
    statement=next(n for n in preflight.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
        and len(n.value.args)==2 and isinstance(n.value.args[1],ast.Constant)
        and n.value.args[1].value=='Complete reviewed current source packet; failed layout not selected')
    predicate=compile(ast.fix_missing_locations(ast.Module(body=[statement],type_ignores=[])),str(assembly.DIAGNOSTIC),'exec')
    try:exec(predicate,dict(require=assembly.require,packet=diag,m=manifest))
    except ValueError:pass
    else:raise AssertionError('Original268 map must fail unchanged preflight')
    exec(predicate,dict(require=assembly.require,packet=diag,m=result))
    old=sys.argv;sys.argv=[str(path)]
    try:
        with contextlib.redirect_stdout(io.StringIO()) as text:ns['main']()
        assert json.loads(text.getvalue())['actor_launches']==0
    finally:sys.argv=old
    # Preserve exact pinned original assembly and original preflight bodies.
    assert assembly.PINS[str(assembly.DIAGNOSTIC)]=='3fb2c9d332eac0c47f7c78d6762d558cb6f344298e88ff4beb7bb02c3f746a2a'
    record=dict(schema='grpo31_current_boot_authority_map_union_source_proof_v2',passed=True,gates=4,negative_controls=negatives,
        exact_diagnostic=diagref,original_map268_fails_new277_predicate=True,new_map277_passes_original_predicate=True,
        exact_original_preflight_require_AST_executed=True,
        only_source_map_union_changed=True,original_model_preflight_and_assembler_source_unchanged=True,
        original_build_or_model_header_executed=False,actor_launches=0,framework_GPU_calls=0,model_library_tensor_trace_archive_payload_bytes=0,
        resource=dict(CPU_affinity=[45],math_threads=1,CUDA_VISIBLE_DEVICES='',wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    (HERE/(PREFIX+'proof-v2.json')).write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record))


if __name__=='__main__':main()
