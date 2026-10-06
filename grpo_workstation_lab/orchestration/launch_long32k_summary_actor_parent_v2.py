"""Root-only fresh actor2; unchanged compiled93 math,21600s bounded lifetime."""
import sys
from pathlib import Path
from types import FunctionType
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'adapters')]
import launch_long32k_summary_actor_parent_v1 as previous
import long32k_summary_actor_v2 as actor
PACKET=previous.G/'reports/long32k_summary_actor_v2_CPU_candidate.json'
NEW=(*previous.NEW,'adapters/long32k_summary_actor_v2.py','adapters/long32k_summary_tmp_v2.py',
    'adapters/long32k_summary_activation_site_v2/sitecustomize.py',
    'orchestration/launch_long32k_summary_actor_parent_v2.py','tests/test_long32k_summary_actor_v2.py')
_scope={**previous.__dict__,'actor':actor,'PACKET':PACKET,'NEW':NEW,'__file__':__file__}
for name,value in previous.__dict__.items():
    if isinstance(value,FunctionType) and value.__globals__ is previous.__dict__:
        function=FunctionType(value.__code__,_scope,value.__name__,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;_scope[name]=function
_source_candidate=_scope['source_candidate']


def source_candidate():
    entries,c,pins=_source_candidate();c['actor']['resources']['timeout_seconds']=21600
    return entries,c,pins


_scope['source_candidate']=source_candidate
previous.require(previous.manifest.__code__.co_consts.count(7200)==1,'Frozen lifetime literal differs')
manifest=FunctionType(previous.manifest.__code__.replace(co_consts=tuple(
    21600 if value==7200 else value for value in previous.manifest.__code__.co_consts)),_scope)
_scope['manifest']=manifest
selected_snapshot=_scope['selected_snapshot'];main=_scope['main']
R,G=previous.R,previous.G;old=previous.old;require=previous.require;p=previous.p


if __name__=='__main__':main()
