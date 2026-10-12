"""Default-off original small32K warmup/reset/Adam1 with local-window attention."""
import argparse
from pathlib import Path
from types import FunctionType, SimpleNamespace

old=__import__('grpo-fullcycle-root-default-20261011-baseline32k-small-sft-worker-profile-v6')
observer=__import__('baseline32k-SFT600-observer-v1')
binding=__import__('baseline32k-small-SFT-native-window-pilot-binding-v1')
HERE,ROOT=old.HERE,old.ROOT
ENTRY=Path(__file__).resolve()
PREP=HERE/'baseline32k-small-SFT-native-window-pilot-PREP-v1.json'
AP=HERE/'baseline32k-small-SFT-native-window-pilot-admitted-v1.json'
require,sha,read,write,load=old.require,old.sha,old.read,old.write,old.load
OPERATION=dict(recipe='small_sft',context_cap=32768,actual_tokens=[32140,32101,32212,32142,32078,32157],
    attention='sdpa_global_native_window512_local',activation_storage='gpu',checkpoint_cache='none',
    trajectory=True,repeats=1,allocator='expandable_segments:True',mlp_chunk_tokens=1024,
    deterministic=False,capture_rank=2,capture_layer=33,capture_repetition=0)

scope=dict(vars(old.guard),ENTRY=ENTRY,PREP=PREP,AP=AP)
for name,value in vars(old.guard).items():
    if isinstance(value,FunctionType) and value.__globals__ is vars(old.guard):
        function=FunctionType(value.__code__,scope,name,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;scope[name]=function
guard=SimpleNamespace(**scope)

def admission(path):
    require(Path(path).resolve()==AP,'Exact new pilot admission')
    prep,plan=read(PREP),read(path)
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True
        and set(plan)==set(prep)|{'root_admission'}
        and all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed')),
        'Exact protected original objective, source, allocation and pilot bounds')
    require(plan['operation']==OPERATION and plan['root_admission']['admitted'] is True,
        'Original flags and root-only local-window pilot admission')
    guard.review_sources(plan)
    for name,digest in plan['source_sha256'].items():require(sha(name)==digest,'Changed pilot source:'+name)
    return plan

def queue_sources(plan):return guard.queue_sources(plan)

def bind_native(native,pilot):
    native.main=observer.private(native.main,pilot,[(
        '    initial_adapter_sha256 = adapter_digest()\n',
        '    initial_adapter_sha256 = adapter_digest()\n    _sft600.initial(initial_adapter_sha256)\n',1)])

EDITS=[
    ("native=load(source,'frozen_native32K_SFT')", "native=load(source,'frozen_native32K_SFT')\n    pilot=binding.Pilot(torch,plan,output,rank)\n    bind_native(native,pilot)",1),
    ("'--repeats','1','--trajectory','--attention','sdpa','--activation-storage','gpu','--checkpoint-cache','none','--profile','--profile-rank','2','--profile-repetition','1']", "'--repeats','1','--trajectory','--attention','sdpa','--activation-storage','gpu','--checkpoint-cache','none']",1),
    ('with chunks.binding(torch, gemma, enabled=True):','with chunks.binding(torch, gemma, enabled=True), pilot.binding(gemma):',1),
    ('            native.main()\n','            native.main()\n        pilot.report()\n',1),
    ("    if rank == 2:\n        require((output/'rank2.trace.json').stat().st_size <= 256*2**20, 'Bounded256MiB retainedtrace')\n    signal.alarm(0)\n",'    signal.alarm(0)  # No profiler is installed in this pilot.\n',1)]
run=observer.private(old.run,None,EDITS,globals_override=dict(guard=guard,binding=binding,bind_native=bind_native))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.run:run(admission(args.plan),args.output)
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"AP_or_dispatch":false}')
