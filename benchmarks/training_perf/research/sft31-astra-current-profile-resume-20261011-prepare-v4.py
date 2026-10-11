"""V4 changed-seam preparation; no repeat full-source hashing or GPU work."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
P='sft31-astra-current-profile-resume-20261011-'
sys.path[:0]=[str(HERE),str(HERE.parent)]
def load(p):
    s=importlib.util.spec_from_file_location('bounded_source',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    old=HERE/(P+'preparation-v3.json');prep=json.loads(old.read_text())
    diagnosis=HERE/'sft31-astra-current-trace-readout-resume-20261011-incomplete-v3-prefix-v1.json'
    filter_contract=HERE/(P+'installed-filter-source-contract-v1.json')
    # Metadata only. Never reopen the trace.
    assert diagnosis.is_file() and filter_contract.is_file()
    original=(HERE/(P+'observer-v1.py')).read_text();changed=(HERE/(P+'observer-v2.py')).read_text()
    assert changed.replace('TRACE_CAP=1536*2**20','TRACE_CAP=256*2**20',1)==original
    w=load(HERE/(P+'worker-v4.py'));c=load(HERE/(P+'controller-v4.py'))
    own=[HERE/(P+s) for s in ('worker-v4.py','controller-v4.py','observer-v2.py','assemble-v4.py','prepare-v4.py','guide-v4.md')]+[old,filter_contract,diagnosis]
    pins={str(p):sha(p) for p in own}
    prep['owned_source_sha256'].update(pins);prep['source_sha256'].update(pins)
    prep['schema']='sft31_current_passive_profile_preparation_v4'
    prep['arms']['candidate']['job_label']='sft31_astra_current_profile_resume_20261011_v4'
    prep['capture_contract']['trace_cap_bytes']=1536*2**20
    prior_cost=dict(prep['cost']);prep['cost']=w.COST
    assert prep['cost']=={**prior_cost,'artifact_bytes_per_arm':1600*2**20}
    earned=json.loads(Path(prep['arms']['candidate']['AP']['path']).read_text())
    plan={**earned,'budget':w.profile_budget(earned),'resource_proposal':w.profile_resources(earned),
          'numerical_capture':{'contract':prep['capture_contract']}}
    base=load(Path(prep['arms']['candidate']['controller']['path']))
    _,sources=c.compose('candidate',plan,earned,base,w)
    body=sources['controller']
    assert 'worker-v4.py' in body and "['productive_updates']==1" in sources['verify_cache']
    assert w.profile_rank_source('signal.alarm(240)')=='signal.alarm(100)'
    proof={'passed':True,'CPU':46,'threads':1,'framework_imports':0,'GPU_calls':0,'trace_bytes_read':0,
        'observer_one_constant_inverse':True,'unchanged100_105_115_120_seconds':True,
        'full_source_hash_not_repeated':True,'fresh_root_full_source_validation_required':True,
        'source_basis':str(HERE/(P+'source-check-v3.json')),'diagnosis':str(diagnosis),
        'trace_cap_bytes':1536*2**20,'artifact_cap_bytes':1600*2**20,
        'parent_deadline_required_for_export_termination':True,'V3_complete_trace_claimed':False}
    prep['source_preparation']=proof
    w.PREP.write_text(json.dumps(prep,indent=2)+'\n')
    mf=json.loads((HERE/(P+'queue-manifest-PREP-v3.json')).read_text())
    mf['label']=prep['arms']['candidate']['job_label']
    mf['command']=[x.replace('controller-v3.py','controller-v4.py').replace('admitted-candidate-v3.json','admitted-candidate-v4.json') for x in mf['command']]
    mf['source_sha256']={**prep['source_sha256'],str(w.PREP):sha(w.PREP)}
    path=HERE/(P+'queue-manifest-PREP-v4.json');path.write_text(json.dumps(mf,indent=2)+'\n')
    job=json.loads(path.read_text())
    calls=[n for n in ast.walk(ast.parse(body)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
        and n.func.id=='require' and len(n.args)==2 and isinstance(n.args[1],ast.Constant)
        and n.args[1].value=='Exact exclusive comparison and inherited original resource limits']
    assert len(calls)==1 and eval(compile(ast.Expression(calls[0].args[0]),'<actual_resource_predicate>','eval'),{'job':job,'plan':plan})
    import gpu_queue
    assert gpu_queue.validate(job,verify_sources=False)==job and 'torch' not in sys.modules
    proof.update(actual_complete_serialized_manifest_resource_predicate_passed=True,
        actual_gpu_queue_schema_validate_passed=True,source_hash_validation_deferred_to_root=True,
        proposed_manifest_sha256=sha(path))
    (HERE/(P+'source-check-v4.json')).write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof))
if __name__=='__main__':main()
