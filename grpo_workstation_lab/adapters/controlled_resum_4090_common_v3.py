"""Final fixed six cells; unchanged original protocol and source proof."""
import copy
from pathlib import Path
from types import FunctionType
import controlled_resum_4090_common_v1 as previous
ROOT=previous.ROOT;LAB=previous.LAB
PANEL=LAB/'experiments/CONTROLLEDRESUM4090PANEL3'
PANEL_UNIT='grpo-lab-controlledresum4090panel3.service'
_scope={**previous.__dict__,'PANEL':PANEL,'PANEL_UNIT':PANEL_UNIT}
for _name,_function in tuple(_scope.items()):
    if isinstance(_function,FunctionType) and _function.__globals__ is previous.__dict__:
        _scope[_name]=FunctionType(_function.__code__,_scope,_function.__name__,_function.__defaults__)
globals().update({name:value for name,value in _scope.items() if not name.startswith('__')})


def sources():
    plan,pins=previous.sources();plan=copy.deepcopy(plan)
    selected=plan['episode_execution']['worker_queue'][12:18]
    require([(row['order'],row['canonical_task_number'],row['arm']) for row in selected]==[
        (12,30,'recent32k'),(13,30,'summary32k'),(14,30,'append262k'),
        (15,2,'summary32k'),(16,2,'append262k'),(17,2,'recent32k')],'Fixed final six queue differs')
    for row in selected:
        raw=Path(row['output_directory']);require(raw.is_relative_to(previous.PANEL),'Original fixed path differs')
        fresh=PANEL/raw.relative_to(previous.PANEL);row['output_directory']=str(fresh)
        argv=row['argv'];argv[argv.index('--output-dir')+1]=str(fresh)
    plan['episode_execution']['worker_queue']=selected
    return plan,pins
