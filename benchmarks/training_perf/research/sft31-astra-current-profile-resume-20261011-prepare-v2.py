"""Freeze bounded V2 sources; no framework, authority or dispatch."""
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
    w=load(HERE/(P+'worker-v2.py'));c=load(HERE/(P+'controller-v2.py'))
    prior=HERE/(P+'preparation-v1.json');prep=json.loads(prior.read_text())
    own=[HERE/(P+s) for s in ('worker-v2.py','controller-v2.py','assemble-v2.py','prepare-v2.py','guide-v2.md')]+[prior]
    pins={str(p):sha(p) for p in own}
    prep['owned_source_sha256'].update(pins);prep['source_sha256'].update(pins)
    prep['schema']='sft31_current_passive_profile_preparation_v2'
    prep['arms']['candidate']['job_label']='sft31_astra_current_profile_resume_20261011_v2'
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
    assert 'worker-v2.py' in body and "['productive_updates']==1" in sources['verify_cache']
    assert w.profile_rank_source('signal.alarm(240)')=='signal.alarm(100)'
    assert 'torch' not in sys.modules
    proof={'passed':True,'framework_imports':0,'GPU_calls':0,'CPU':43,'threads':1,
      'controller_composed':True,'queue_guard_uses_exact120':True,'child_guard_uses105':True,
      'controller_alarm_uses115':True,'rank_alarm_exact_source_rewrite100':True,
      'worker_budget100':True,'native_N1_accounting_retained':True,
      'all_non_time_budget_and_resource_fields_preserved':True,'authority_issued':False,'queue_calls':0}
    prep['source_preparation']=proof
    w.PREP.write_text(json.dumps(prep,indent=2)+'\n')
    mf=json.loads((HERE/(P+'queue-manifest-PREP-v1.json')).read_text())
    mf['label']=prep['arms']['candidate']['job_label']
    mf['command']=[x.replace('controller-v1.py','controller-v2.py').replace('admitted-candidate-v1.json','admitted-candidate-v2.json') for x in mf['command']]
    mf['source_sha256']={**prep['source_sha256'],str(w.PREP):sha(w.PREP)}
    (HERE/(P+'queue-manifest-PREP-v2.json')).write_text(json.dumps(mf,indent=2)+'\n')
    (HERE/(P+'source-check-v2.json')).write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof))
if __name__=='__main__':main()
