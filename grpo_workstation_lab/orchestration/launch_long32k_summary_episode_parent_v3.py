"""Root-only fresh128-step validation episode; default dry, same original warm actor."""
import sys
from pathlib import Path
from types import FunctionType,SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import launch_long32k_summary_episode_parent_v1 as previous

ID='LONG32KSUMMARYEPISODE3';UNIT='grpo-lab-long32ksummaryepisode3.service'
R=previous.R;G=previous.G;O=G/'experiments'/ID
PACKET=G/'reports/long32k_summary_episode_v3_CPU_candidate.json'
NEW=(*previous.NEW,'reports/long32k_summary_episode_v1_CPU_candidate.json',
    'adapters/long32k_summary_capture_runner_v3.py','adapters/long32k_summary_episode_entry_v3.py',
    'orchestration/launch_long32k_summary_episode_parent_v3.py','tests/test_long32k_summary_episode_v3.py',
    'adapters/summary_fidelity_API_projection_v1.py',
    'tests/summary_fidelity_API_projection_CPU_checks_v1.py',
    'adapters/long32k_summary_capture_runner_v2.py','adapters/long32k_summary_episode_entry_v2.py',
    'orchestration/launch_long32k_summary_episode_parent_v2.py','tests/test_long32k_summary_episode_v2.py',
    'reports/long32k_summary_episode_v2_CPU_candidate.json',
    'reports/summary_fidelity_API_projection_actual_episode2_CPU_regression_v1.json')
require=previous.require;p=previous.p
sys.path.insert(0,str(G/'adapters'))
import summary_fidelity_API_projection_v1 as projection


def selected_snapshot(candidate):
    owner,selected=previous.actors.selected_snapshot(candidate)
    require(owner['main_pid']==484296 and owner['main_start_ticks']==5103680 and
        owner['invocation_id']=='3905fb0e15904a43b2c3866684346aee','Same original warm actor1 required')
    return owner,selected


actors=SimpleNamespace(actor=previous.actors.actor,PACKET=previous.actors.PACKET,
    selected_snapshot=selected_snapshot)
_scope={**previous.__dict__,'ID':ID,'UNIT':UNIT,'O':O,'PACKET':PACKET,'NEW':NEW,'actors':actors}
for _name,_function in tuple(_scope.items()):
    if isinstance(_function,FunctionType) and _function.__globals__ is previous.__dict__:
        _copy=FunctionType(_function.__code__,_scope,_function.__name__,_function.__defaults__,_function.__closure__)
        _copy.__kwdefaults__=_function.__kwdefaults__;_scope[_name]=_copy


def _replace(function,changes):
    for old in changes:require(function.__code__.co_consts.count(old)==1,'Frozen literal shape changed: '+str(old))
    return FunctionType(function.__code__.replace(co_consts=tuple(changes.get(value,value)
        if isinstance(value,(str,int)) else value for value in function.__code__.co_consts)),_scope)


episode=_replace(previous.episode,{'adapters/long32k_summary_capture_runner_v1.py':'adapters/long32k_summary_capture_runner_v3.py',
    'base/attempt_00_seed_2026100302':'base/attempt_02_seed_2026100302','64':'128'})
_scope['episode']=episode
_build=_replace(previous.build,{'adapters/long32k_summary_episode_entry_v1.py':'adapters/long32k_summary_episode_entry_v3.py',
    2100:3720,1800:3600})


def build():
    candidate,manifest,pins=_build()
    pins.update(projection.source_pins())
    manifest['source_projection']='exact bound acting-model API preparation, with indexed raw trajectory preserved'
    manifest['resource_request']['timeout_stop_seconds']=120
    manifest['cleanup_timeout_seconds']=120
    return candidate,manifest,pins


_scope['build']=build
bound=_replace(previous.bound,{1800:3600});_scope['bound']=bound
main=_scope['main']


if __name__=='__main__':main()
