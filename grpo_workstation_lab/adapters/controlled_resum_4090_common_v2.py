"""Fixed second six cells; unchanged original protocol and source proof."""
import copy
from pathlib import Path
from types import FunctionType
import controlled_resum_4090_common_v1 as previous
ROOT=previous.ROOT;LAB=previous.LAB
PANEL=LAB/'experiments/CONTROLLEDRESUM4090PANEL2'
PANEL_UNIT='grpo-lab-controlledresum4090panel2.service'
_scope={**previous.__dict__,'PANEL':PANEL,'PANEL_UNIT':PANEL_UNIT}
for _name,_function in tuple(_scope.items()):
    if isinstance(_function,FunctionType) and _function.__globals__ is previous.__dict__:
        _scope[_name]=FunctionType(_function.__code__,_scope,_function.__name__,_function.__defaults__)
globals().update({name:value for name,value in _scope.items() if not name.startswith('__')})


def sources():
    plan,pins=previous.sources();plan=copy.deepcopy(plan)
    selected=plan['episode_execution']['worker_queue'][6:12]
    require([(row['order'],row['canonical_task_number'],row['arm']) for row in selected]==[
        (6,8,'summary32k'),(7,8,'append262k'),(8,8,'recent32k'),
        (9,19,'append262k'),(10,19,'recent32k'),(11,19,'summary32k')],'Fixed next six queue differs')
    for row in selected:
        raw=Path(row['output_directory']);require(raw.is_relative_to(previous.PANEL),'Original fixed path differs')
        fresh=PANEL/raw.relative_to(previous.PANEL);row['output_directory']=str(fresh)
        argv=row['argv'];argv[argv.index('--output-dir')+1]=str(fresh)
    plan['episode_execution']['worker_queue']=selected
    return plan,pins
