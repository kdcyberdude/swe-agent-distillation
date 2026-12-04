"""Bounded fourteen-resident/fourteen-actor native SWE scheduling screen."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
from pathlib import Path
import types

import inference_adk_31b_progress_native as parent
import inference_adk_31b_mtp4_pairs_cpu as cpu

CONFIGURE,SCREEN=parent.configure,parent.screen
BASE=parent.BASE
SCHEDULER='inference_31b_fourteen_progress.FourteenProgressScheduler'
EXTENSION='inference_31b_fourteen_worker.FourteenCPUFeedbackWitness'
HANDLER='FourteenLaneCPUFeedbackHandler'
MINIMUM_POOL_BLOCKS=24097  # CPU peak23073 plus1024 blocks of headroom.
contract=parent.contract


def configure(benchmark,spec,cache):
    CONFIGURE(benchmark,spec,cache);normalize=benchmark.normalize
    def configured(config,prepared=None):
        value=normalize(config,prepared);args=value['vllm_extra_args']
        for flag,old,new in (('--max-num-seqs','12','14'),
                ('--scheduler-cls',parent.SCHEDULER,SCHEDULER),
                ('--worker-extension-cls',parent.parent.EXTENSION,EXTENSION)):
            index=args.index(flag)+1;assert args[index]==old;args[index]=new
        return value
    benchmark.normalize=configured


def fourteen_screen(original):
    # Preserve the live original globals: outer policy screens wrap campaign
    # dynamically. Copying its globals would bypass those preactor gates.
    source=inspect.getsource(original);before="r['max_requests'] == 12";after="r['max_requests'] == 14"
    assert source.count(before)==1
    changed=source.replace(before,after)
    assert ast.dump(ast.parse(changed.replace(after,before)))==ast.dump(ast.parse(source))
    namespace={};exec(compile(changed,inspect.getsourcefile(original),'exec'),original.__globals__,namespace)
    return types.FunctionType(namespace[original.__name__].__code__,original.__globals__,
        original.__name__,original.__defaults__,original.__closure__)


def fourteen_pool(max_workers):
    assert max_workers==6
    return ThreadPoolExecutor(max_workers=14)


def campaign(selected,config,directory,worker,*,clock):
    memory=json.loads((directory/'native_mtp4_lanes12/before_KV.json').read_text())['results']
    assert len(memory)==6 and {r['rank'] for r in memory}==set(range(6))
    assert all(r['max_requests']==14 and r['num_blocks']>=MINIMUM_POOL_BLOCKS
        and r['capacity']==2048 and r['max_in_flight_tokens']==14336 and not r['hybrid_disabled'] for r in memory)
    original=BASE.native.campaign;namespace=original.__globals__.copy()
    namespace['ThreadPoolExecutor']=fourteen_pool
    namespace['range']=lambda n:range(14) if n==6 else range(n)
    function=types.FunctionType(original.__code__,namespace,original.__name__,original.__defaults__,original.__closure__)
    result=function(selected,config,directory,worker,clock=clock)
    result['actor_lanes']=14;result['scope']=result['scope'].replace('six-lane','fourteen-lane')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def screen(*args,**kwargs):
    result=SCREEN(*args,**kwargs)
    result['scope']=result['scope'].replace('native12/120s','native14/120s').replace('/12slots','/14slots')
    result['fourteen_resident_screen']=dict(max_requests=14,actor_lanes=14,
        minimum_actual_pool_blocks=MINIMUM_POOL_BLOCKS,legacy_evidence_folder='native_mtp4_lanes12',
        legacy_phase_name='MTP4_native_ADK12',arithmetic_and_native_callbacks_unchanged=True)
    (args[2]/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def run(args,spec):
    before=parent.configure,parent.screen,cpu.SCREEN,cpu.HANDLER,BASE.campaign
    parent.configure,parent.screen=configure,screen
    cpu.SCREEN,cpu.HANDLER,BASE.campaign=fourteen_screen(cpu.SCREEN),HANDLER,campaign
    try:return parent.run(args,spec)
    finally:parent.configure,parent.screen,cpu.SCREEN,cpu.HANDLER,BASE.campaign=before


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    run(args,json.loads(args.spec.read_text()))
