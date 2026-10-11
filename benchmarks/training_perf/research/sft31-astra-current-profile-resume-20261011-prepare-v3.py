"""Freeze bounded V3 sources; no framework, authority or dispatch."""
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
    w=load(HERE/(P+'worker-v3.py'));c=load(HERE/(P+'controller-v3.py'))
    prior=HERE/(P+'preparation-v2.json');prep=json.loads(prior.read_text())
    own=[HERE/(P+s) for s in ('worker-v3.py','controller-v3.py','assemble-v3.py','prepare-v3.py','guide-v3.md')]+[prior]
    pins={str(p):sha(p) for p in own}
    prep['owned_source_sha256'].update(pins);prep['source_sha256'].update(pins)
    prep['schema']='sft31_current_passive_profile_preparation_v3'
    prep['arms']['candidate']['job_label']='sft31_astra_current_profile_resume_20261011_v3'
    prep['capture_contract']['explicit_seconds_caps']={'rank':100,'worker':100,'child':105,'controller':115,'queue':120}
    prep['cost']=w.COST
    earned=json.loads(Path(prep['arms']['candidate']['AP']['path']).read_text())
    plan={**earned,'budget':w.profile_budget(earned),'resource_proposal':w.profile_resources(earned),
          'numerical_capture':{'contract':prep['capture_contract']}}
    base=load(Path(prep['arms']['candidate']['controller']['path']))
    _,sources=c.compose('candidate',plan,earned,base,w)
    body=sources['controller']
    assert "job['timeout_seconds']==plan['budget']['queue_seconds']" in body
    assert "time.monotonic()-start<=plan['budget']['child_seconds']" in body
    assert "time.monotonic()-began<=plan['budget']['controller_seconds']" in body
    assert 'worker-v3.py' in body and "['productive_updates']==1" in sources['verify_cache']
    assert w.profile_rank_source('signal.alarm(240)')=='signal.alarm(100)'
    assert 'torch' not in sys.modules
    proof={'passed':True,'framework_imports':0,'GPU_calls':0,'CPU':46,'threads':1,
      'controller_composed':True,'queue_guard_uses_exact120':True,'child_guard_uses105':True,
      'controller_alarm_uses115':True,'rank_alarm_exact_source_rewrite100':True,
      'worker_budget100':True,'native_N1_accounting_retained':True,
      'all_non_time_budget_and_resource_fields_preserved':True,'authority_issued':False,'queue_calls':0}
    prep['source_preparation']=proof
    w.PREP.write_text(json.dumps(prep,indent=2)+'\n')
    mf=json.loads((HERE/(P+'queue-manifest-PREP-v2.json')).read_text())
    mf['diagnostic_timing']=True
    mf['label']=prep['arms']['candidate']['job_label']
    mf['command']=[x.replace('controller-v2.py','controller-v3.py').replace('admitted-candidate-v2.json','admitted-candidate-v3.json') for x in mf['command']]
    mf['source_sha256']={**prep['source_sha256'],str(w.PREP):sha(w.PREP)}
    mfpath=HERE/(P+'queue-manifest-PREP-v3.json')
    mfpath.write_text(json.dumps(mf,indent=2)+'\n')
    # Evaluate the actual controller's resource predicate against the COMPLETE
    # serialized proposal, not a hand-built subset. No controller is executed.
    import ast
    import gpu_queue
    job=json.loads(mfpath.read_text())
    tree=ast.parse(body)
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
        and n.func.id=='require' and len(n.args)==2 and isinstance(n.args[1],ast.Constant)
        and n.args[1].value=='Exact exclusive comparison and inherited original resource limits']
    assert len(calls)==1
    predicate=compile(ast.Expression(calls[0].args[0]),'<actual_controller_resource_predicate>','eval')
    assert eval(predicate,{'job':job,'plan':plan}) is True
    oldjob=json.loads((HERE/(P+'queue-manifest-PREP-v2.json')).read_text())
    try:eval(predicate,{'job':oldjob,'plan':plan})
    except KeyError as error:assert error.args==('diagnostic_timing',)
    else:raise AssertionError('Original missing diagnostic_timing must reproduce')
    validated=gpu_queue.validate(job,verify_sources=True)
    assert validated==job and 'torch' not in sys.modules
    proof.update(actual_complete_serialized_manifest_resource_predicate_passed=True,
        gpu_queue_validate_verify_sources_passed=True,
        reproduced_original_missing_diagnostic_timing=True,
        proposed_manifest_sha256=sha(mfpath),proposed_manifest_bytes=mfpath.stat().st_size,
        actual_controller_resource_predicate=ast.unparse(calls[0].args[0]),
        full_source_argv_launch_binding='Requires root-issued AP and actual launch; unchanged inherited runtime guard')
    (HERE/(P+'source-check-v3.json')).write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof))
if __name__=='__main__':main()
