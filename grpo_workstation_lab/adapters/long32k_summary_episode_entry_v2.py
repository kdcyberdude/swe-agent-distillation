"""Fresh episode2; only identity, attempt,128 steps and3600-second bound change."""
import sys
from pathlib import Path
from types import FunctionType
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'orchestration')]
import long32k_summary_episode_entry_v1 as previous

ID='LONG32KSUMMARYEPISODE2';UNIT='grpo-lab-long32ksummaryepisode2.service'
_scope={**previous.__dict__,'ID':ID,'UNIT':UNIT}
for _name,_function in tuple(_scope.items()):
    if isinstance(_function,FunctionType) and _function.__globals__ is previous.__dict__:
        _copy=FunctionType(_function.__code__,_scope,_function.__name__,_function.__defaults__,_function.__closure__)
        _copy.__kwdefaults__=_function.__kwdefaults__;_scope[_name]=_copy
previous.require(previous._validate.__code__.co_consts.count(64)==1,'Frozen64-step validator shape changed')
_scope['_validate']=FunctionType(previous._validate.__code__.replace(co_consts=tuple(
    128 if value==64 else value for value in previous._validate.__code__.co_consts)),previous._validate.__globals__)
_previous_main=previous.main.__code__
previous.require(_previous_main.co_consts.count(1800)==1 and
    _previous_main.co_consts.count('base/attempt_00_seed_2026100302')==1,'Frozen episode bound/attempt shape changed')
main=FunctionType(_previous_main.replace(co_consts=tuple(
    3600 if value==1800 else 'base/attempt_01_seed_2026100302' if value=='base/attempt_00_seed_2026100302'
    else value for value in _previous_main.co_consts)),_scope)
_validate=_scope['_validate'];native_join=_scope['native_join'];compaction_evidence=_scope['compaction_evidence']


if __name__=='__main__':main()
