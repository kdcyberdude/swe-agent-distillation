"""Profile V4: explicit120s envelope; native source/model/objective retained."""
import sys
if __name__=='__main__' and '--run' not in sys.argv:
    print('{"default_off":true,"GPU_calls":0}');raise SystemExit
import hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREFIX='sft31-astra-current-profile-resume-20261011-'
p=HERE/(PREFIX+'worker-v1.py')
ns={'__name__':'profile_v1_source','__file__':str(p)}
exec(compile(p.read_bytes(),str(p),'exec'),ns)
source=ns['source']
assert source.count("'observer-v1.py'")==1
source=source.replace("'observer-v1.py'","'observer-v2.py'",1)
before="changed = {'schema', 'job_label', 'source_sha256', 'numerical_capture'}"
after="changed = {'schema', 'job_label', 'source_sha256', 'numerical_capture', 'budget', 'resource_proposal'}"
assert source.count(before)==1
source=source.replace(before,after,1)
before="    capture = plan['numerical_capture']"
after="    require(plan['budget']==profile_budget(earned) and plan['resource_proposal']==profile_resources(earned), 'Exact reduced100/105/115/120s budgets; other resources unchanged')\n"+before
assert source.count(before)==1
source=source.replace(before,after,1)
exec(compile(source,__file__+':explicit_reduced_budget_only','exec'),globals())
PREP=HERE/(PREFIX+'preparation-v4.json')
APS={arm:HERE/(PREFIX+'admitted-'+arm+'-v4.json') for arm in ('candidate',)}
COST={**COST,'arm_seconds_max':120,'observer_clone_bytes_per_arm':0,
      'artifact_bytes_per_arm':1600*2**20,'source_metadata_bytes':64*2**20}

def profile_budget(earned):
    return {**earned['budget'],'rank_seconds':100,'worker_seconds':100,
            'child_seconds':105,'controller_seconds':115,'queue_seconds':120}

def profile_resources(earned):
    return {**earned['resource_proposal'],'rank_alarm_seconds':100,'whole_child_seconds':105,
            'controller_seconds':115,'queue_hard_seconds':120}

_original_capture_tensor_source=capture_tensor_source

def capture_tensor_source(source):
    observer=load(HERE/(PREFIX+'observer-v2.py'),'passive_current_profile')
    return observer.phase_source(_original_capture_tensor_source(source))

_original_build_route=build_route

def profile_rank_source(source):
    before='signal.alarm(240)';after='signal.alarm(100)'
    require(source.count(before)==1 and after not in source,'One original current rank deadline')
    changed=source.replace(before,after,1)
    require(changed.replace(after,before,1)==source,'Only rank deadline changes')
    return changed

def build_route(arm,plan,earned,base,output,prep):
    route=_original_build_route(arm,plan,earned,base,output,prep)
    previous=route.namespace['route_main_source']
    def bounded(source):return profile_rank_source(previous(source))
    route.namespace['route_main_source']=bounded
    route.runtime.plan=plan
    return route

if __name__=='__main__':main()
