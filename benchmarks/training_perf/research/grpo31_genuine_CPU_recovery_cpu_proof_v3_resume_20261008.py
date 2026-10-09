"""Focused source/API proof of the sole unused updated-policy import removal."""
import argparse
import ast
import builtins
import copy
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grpo31_genuine_CPU_recovery_v3_resume_20261008 as r
checks=[]


def check(name,value):
    if not value:raise AssertionError(name)
    checks.append(name)


def rejects(name,fn):
    try:fn()
    except ValueError:checks.append(name);return
    raise AssertionError(name)


def main():
    began=time.monotonic();os.sched_setaffinity(0,{46,47});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    source=r.ADAPTERS/'single5090_native_policy_verify_v1.py';original=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='native_join')
    fixed,removed=r.base_join_tree(source.read_text());inverse=copy.deepcopy(fixed.body[0])
    index=next(i for i,n in enumerate(original.body) if isinstance(n,ast.Import) and ast.unparse(n)=='import postupdate27_sync_probe_v2 as updated_join')
    inverse.body.insert(index,removed)
    check('sole_unused_updated_import_inverse_AST_exact',ast.dump(inverse,include_attributes=False)==ast.dump(original,include_attributes=False))
    check('all_BASE_geometry_sampler_source_finish_checks_AST_unchanged',len(original.body)-len(fixed.body[0].body)==1)
    import_names=[a.name for n in ast.walk(fixed) if isinstance(n,ast.Import) for a in n.names]
    check('reachable_join_imports_only_original_common_and_sampler',import_names==['fresh_grounded_K6_common_v1','live_sampler_binding_v2'])
    rejects('nonBASE_rejected_before_PP1_object_import_or_call',lambda:r.base_native_join(None,dict(policy=dict(version='updated')),{},{ }))
    rejects('missing_exact_updated_import_fails_source_seam',lambda:r.base_join_tree(ast.unparse(fixed)))
    used=[];geometry=SimpleNamespace(validate_binding=lambda b:used.append('geometry'),validate_resident=lambda x:used.append('resident'))
    frozen_join=lambda *a:dict(all_pp=[dict(after_path='post.json')],native=dict(actions=[7]),native_terminal_sha256='terminal')
    common=SimpleNamespace(base_native_join=frozen_join)
    sampler=SimpleNamespace(bind_captured_completion=lambda *a:None)
    def fake_import(name,*a,**kw):
        used.append('import:'+name)
        if name=='fresh_grounded_K6_common_v1':return common
        if name=='live_sampler_binding_v2':return sampler
        if name=='postupdate27_sync_probe_v2':raise AssertionError('Unreachable updated dependency imported')
        return builtins.__import__(name,*a,**kw)
    base=dict(__file__=str(source),__builtins__={**builtins.__dict__,'__import__':fake_import},geometry=geometry,source=SimpleNamespace(load=lambda p:dict(all60_layer_identity_unchanged=True),require=r.require),
        inspect=__import__('inspect'),ast=ast,Path=Path)
    # Original PP1 wrapper inspects the frozen base join source for exactly its head2 clause.
    # This synthetic base implementation does no files/services and has the same interface.
    code="def base_native_join(binding,body,response,bind_completion):\n    worker={'pp_rank':0}\n    if worker['pp_rank'] == 2:\n        return dict(all_pp=[dict(after_path='post.json')],native=dict(actions=[7]),native_terminal_sha256='terminal')\n"
    with __import__('tempfile').TemporaryDirectory() as tmp:
        helper=Path(tmp)/'synthetic-base-join.py';helper.write_text(code);ns={};exec(compile(code,str(helper),'exec'),ns);common.base_native_join=ns['base_native_join']
        exec(compile(fixed,str(source),'exec'),base)
        binding=dict(policy=dict(version='base'),acting=dict(workers=[dict(resident_path='resident.json')]))
        result=base['native_join'](binding,{},{} )
        check('synthetic_BASE_join_reaches_exact_original_sampler_and_head0_branch',result==dict(all_pp=[dict(after_path='post.json')],native=dict(actions=[7]),native_terminal_sha256='terminal'))
        check('unused_updated_import_never_executed',used==['import:fresh_grounded_K6_common_v1','import:live_sampler_binding_v2','geometry','resident'])
    # Recursively inspect top-level local import dependencies, no imports executed.
    roots=[r.ADAPTERS,r.LAB/'orchestration',r.ROOT/'benchmarks',HERE];seen={};queue=[r.ADAPTERS/'fresh_grounded_K6_common_v1.py',r.ADAPTERS/'live_sampler_binding_v2.py']
    while queue:
        path=queue.pop()
        if path in seen:continue
        tree=ast.parse(path.read_text());imports=[]
        for node in tree.body:
            if isinstance(node,ast.Import):imports.extend(a.name for a in node.names)
            if isinstance(node,ast.ImportFrom) and node.level==0 and node.module:imports.append(node.module)
        seen[path]=imports
        for name in imports:
            for root in roots:
                candidate=root/(name.replace('.','/')+'.py')
                if candidate.exists():queue.append(candidate);break
    check('BASE_join_top_level_local_dependencies_do_not_import_frameworks',not any(name.split('.')[0] in r.FORBIDDEN for values in seen.values() for name in values))
    check('no_framework_GPU_service_or_actual_density_execution',not any(name in sys.modules for name in r.FORBIDDEN))
    result=dict(schema='grpo31_genuine_archived_CPU_recovery_proof_v3',status='PASS',created_utc=datetime.now(timezone.utc).isoformat(),checks=checks,check_count=len(checks),source_sha256=r.sha(r.__file__),
        prior41check_proof=dict(path=str(HERE/'grpo31-genuine-CPU-recovery-resume-20261008-cpu-proof-v2.json'),sha256=r.sha(HERE/'grpo31-genuine-CPU-recovery-resume-20261008-cpu-proof-v2.json'),repeated=False),
        exact_original_PP1_join_source=dict(path=str(source),sha256=r.sha(source)),top_level_dependency_audit={str(p):dict(sha256=r.sha(p),imports=names) for p,names in seen.items()},
        resources=dict(CPU_affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_imports=0,GPU_calls=0,service_calls=0,actual_density_payloads_read=0),
        limits='Focused fake BASE wrapper and inverse AST only; no actual join/head values or density errors assessed. Existing full41 archive/projection/chronology proof reused; all original native verifier math untouched.')
    with args.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),local_dependencies=len(seen),resources=result['resources'])))


if __name__=='__main__':main()
