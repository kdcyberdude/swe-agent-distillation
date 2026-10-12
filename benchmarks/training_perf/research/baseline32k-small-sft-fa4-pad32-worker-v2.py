"""Original pad32 ingress; exact newAP/worker and2GiB resource metadata."""
from pathlib import Path
from types import FunctionType
base=__import__('baseline32k-small-sft-fa4-pad32-worker-v1')
operation=__import__('baseline32k-small-sft-fa4-pad32-operation-v2')
HERE,ROOT,native=base.HERE,base.ROOT,base.native
require,read,write,sha,stable_stat,restore=(getattr(base,name) for name in ('require','read','write','sha','stable_stat','restore'))
PREFIX=base.PREFIX;ENTRY=Path(__file__).resolve();PREP=HERE/(PREFIX+'PREP-v2.json');AP=HERE/(PREFIX+'admitted-v2.json')
EXECUTION,config=base.EXECUTION,base.config
original_validate=FunctionType(base.original_validate.__code__,dict(base.original_validate.__globals__,operation=operation),'original_validate')
validate_plan=FunctionType(base.validate_plan.__code__,dict(base.validate_plan.__globals__,original_validate=original_validate),'validate_plan')
scope=dict(base.scope,AP=AP,PREP=PREP,ENTRY=ENTRY,EXECUTION=EXECUTION,operation=operation,
    validate_plan=validate_plan,__file__=__file__,__doc__=__doc__)
for name in ('admission','queue_sources','identity_gate'):
    old=getattr(base,name);scope[name]=FunctionType(old.__code__,scope,name,old.__defaults__,old.__closure__)
    globals()[name]=scope[name]
class Operation:
    remaining=staticmethod(operation.base.base.remaining)
    @staticmethod
    def configure(binding,deadline,*,enabled=False):
        return operation.configure(binding,deadline,output=runtime['output'],enabled=enabled)
runtime={}
resolver=FunctionType(base.resolver.__code__,dict(base.resolver.__globals__,operation=Operation),'resolve_backend')
def resolve_backend(plan,output,deadline):
    runtime['output']=output
    return resolver(plan,output,deadline)
scope['resolve_backend']=resolve_backend
run=FunctionType(base.run.__code__,scope,'run',base.run.__defaults__,base.run.__closure__)
scope['run']=run
main=FunctionType(base.main.__code__,scope,'main',base.main.__defaults__,base.main.__closure__)
if __name__=='__main__':main()
