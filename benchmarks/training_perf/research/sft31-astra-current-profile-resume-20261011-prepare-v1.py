"""Bounded stdlib-only preparation; writes no admission, queue state or leases."""
import ast
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import os
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
P='sft31-astra-current-profile-resume-20261011-'
OLD='sft31-current-first-local-attention-reference-resume-20261011-'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    spec=importlib.util.spec_from_file_location('passive_profile_source',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
    worker=load(HERE/(P+'worker-v1.py'));observer=load(HERE/(P+'observer-v1.py'))
    prior_path=HERE/(OLD+'preparation-v1.json');prior=json.loads(prior_path.read_text())
    scope_path=HERE/'sft31-current-local-keysplit-operation-prep-resume-20261011-profile-scope-v1.py'
    scope=load(scope_path);native=scope.provider().render();labeled=scope.render()
    assert scope.inverse(labeled)==native
    a=observer.code_named(compile(native,'native','exec'),'vjp');b=observer.code_named(compile(labeled,'label','exec'),'vjp')
    assert a.co_freevars==b.co_freevars
    samples=['with storage, torch.profiler.record_function("SFT/forward"):\n    pass\n']
    for s in samples:ast.parse(observer.phase_source(s))
    own=[HERE/(P+x) for x in ('worker-v1.py','controller-v1.py','observer-v1.py','prepare-v1.py','guide-v1.md')]
    owned={**prior['owned_source_sha256'],str(prior_path):digest(prior_path),str(scope_path):digest(scope_path),**{str(p):digest(p) for p in own}}
    compat=HERE/'sft31-current-combined-route-profile-resume-20261010-activity-filter-CPU-compatibility-v1.json'
    assert digest(compat)=='10300ac49784997d7313694f05a3fc3b60e5cdf35a7ab0ed070efe212e9b1e03'
    owned[str(compat)]=digest(compat)
    sources={**prior['source_sha256'],**owned}
    sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent))
    controller=load(HERE/(P+'controller-v1.py'))
    arm=prior['arms']['candidate']
    earned=json.loads(Path(arm['AP']['path']).read_text())
    base=load(Path(arm['controller']['path']))
    _,composed=controller.compose('candidate',{**earned,'numerical_capture':{'contract':{'productive_updates':1}}},earned,base,worker)
    assert "['productive_updates']==1" in composed['verify_cache']
    assert "output.mkdir(exist_ok=False)" in composed['controller'] and "active.mkdir()" in composed['controller']
    proof=dict(passed=True,actual_controller_composed=True,original_N1_cache_accounting_composed=True,output_creation_verified=True,NUMEXPR_initialized_before_provider_import=True,framework_imports=0,GPU_calls=0,original_registry_keys=len(prior['source_sha256']),
        current_gQ_full_source_inverse=True,current_gQ_freevars_preserved=True,
        native_N1_verifier_contract_key_present=True,default_off=True,
        limitation='CPU-only source/controller composition; independent review, actual runtime fit and fresh root authority remain required')
    assert 'torch' not in sys.modules
    prep=dict(schema='sft31_current_passive_profile_preparation_v1',default_off=True,dispatch_allowed=False,
        cost=worker.COST,qualification=worker.QUALIFICATION,arms={'candidate':deepcopy(prior['arms']['candidate'])},
        owned_source_sha256=owned,source_sha256=sources,
        capture_contract=dict(schema='sft31_current_passive_profile_contract_v1',productive_updates=1,profile_rank=5,
            native_warmup_reset=True,trace_cap_bytes=observer.TRACE_CAP,tensor_clone_bytes=0,
            qualification=worker.QUALIFICATION,CPU_and_CUDA_activity=True,CPU_activity_filter=["USER_ANNOTATION","EXTERNAL_CORRELATION"],CUDA_sync_events=True,raw_ATen_CPU_ops=False,shapes=False,stacks=False,memory_profile=False,
            current_gQ_label_exact_inverse=True,observer_overhead_included=True),
        source_preparation=proof,fresh_root_review_cost_authority_required=True)
    prep['arms']['candidate']['job_label']='sft31_astra_current_profile_resume_20261011_v1'
    prep['arms']['candidate'].pop('capture_tensor_sha256',None)
    target=HERE/(P+'preparation-v1.json')
    target.write_text(json.dumps(prep,indent=2)+'\n')
    earned=json.loads(Path(prep['arms']['candidate']['AP']['path']).read_text())
    manifest=dict(label=prep['arms']['candidate']['job_label'],kind='diagnostic',gpus=list(range(6)),
        cpu_threads=24,worker_threads=4,max_ram_gib=180,timeout_seconds=120,
        decision='Current Adam1 CPU/CUDA critical path: synchronous backward gathers/equal/synchronizations versus current gQ and projection GEMMs; diagnostic only.',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(P+'controller-v1.py')),'--run','--plan',str(worker.APS['candidate']),'--output','{output}'],
        environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},source_sha256={**sources,str(target):digest(target)},
        max_gpu_memory_mib=earned['budget']['GPU_memory_MiB'])
    # Root adds exactly its AP, source-review, cost, fresh authority pins before enqueue.
    (HERE/(P+'queue-manifest-PREP-v1.json')).write_text(json.dumps(manifest,indent=2)+'\n')
    (HERE/(P+'source-check-v1.json')).write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof))
if __name__=='__main__':main()
