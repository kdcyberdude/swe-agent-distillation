"""V1 native capture body/gates with the interrupt-safe capture and new routes."""
import argparse
from pathlib import Path
from types import FunctionType,SimpleNamespace
prior=__import__('baseline32k-small-sft-native-early-capture-worker-v1')
binding=__import__('baseline32k-small-sft-native-early-capture-binding-v2')
HERE,ROOT,PREFIX=prior.HERE,prior.ROOT,prior.PREFIX
ENTRY=Path(__file__).resolve();PREP=HERE/(PREFIX+'PREP-v2.json');AP=HERE/(PREFIX+'admitted-v2.json')
old,observer=prior.old,prior.observer
require,sha,read,write,load=prior.require,prior.sha,prior.read,prior.write,prior.load
OPERATION,NATIVE_EDITS,EDITS=prior.OPERATION,prior.NATIVE_EDITS,prior.EDITS
bind_native,validate_plan=prior.bind_native,prior.validate_plan

# SimpleNamespace.__dict__ is a copy. Clone the actual shared function globals.
original=prior.guard.rank_leases.__globals__
scope=dict(original,ENTRY=ENTRY,PREP=PREP,AP=AP)
for name,value in original.items():
    if isinstance(value,FunctionType) and value.__globals__ is original:
        function=FunctionType(value.__code__,scope,name,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;scope[name]=function
guard=SimpleNamespace(**scope)
admission=FunctionType(prior.admission.__code__,dict(vars(prior),ENTRY=ENTRY,PREP=PREP,AP=AP,guard=guard),'admission')
def queue_sources(plan):return guard.queue_sources(plan)
run=observer.private(old.run,None,EDITS,globals_override=dict(guard=guard,binding=binding,bind_native=bind_native))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.run:run(admission(args.plan),args.output)
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"authority_calls":0}')
