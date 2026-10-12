"""Exact frozen FA4 ingress; only candidate future-padding operation differs."""
from pathlib import Path
from types import FunctionType
base=__import__('baseline32k-small-sft-fa4-local32k-worker-v1')
operation=__import__('baseline32k-small-sft-fa4-pad32-operation-v1')
HERE,ROOT,native=base.HERE,base.ROOT,base.native
require,read,write,sha,stable_stat,restore=(getattr(base,name) for name in ('require','read','write','sha','stable_stat','restore'))
PREFIX='baseline32k-small-sft-fa4-pad32-'
ENTRY=Path(__file__).resolve();PREP=HERE/(PREFIX+'PREP-v1.json');AP=HERE/(PREFIX+'admitted-v1.json')
EXECUTION=base.EXECUTION
config=base.config
original_validate=FunctionType(base.validate_plan.__code__,dict(base.validate_plan.__globals__,operation=operation),'original_validate')
def validate_plan(prep,plan):
    original_validate(prep,plan)
    require(plan['padding']==dict(original_tokens=32212,physical_tokens=32224,new_future_zero_rows=12,causal_alignment_offset=0,
        original_native_and_FP32_unpadded=True,new_dQ_dK_dV_rows_exact_zero_required=True,padding_useful_FLOPs=0),
        'Exact candidate-only future padding; native/reference/originaluseful work unchanged')
    return plan
scope=dict(base.scope,AP=AP,PREP=PREP,ENTRY=ENTRY,EXECUTION=EXECUTION,operation=operation,
    validate_plan=validate_plan,__file__=__file__,__doc__=__doc__)
for name in ('admission','queue_sources','identity_gate'):
    old=getattr(base,name);scope[name]=FunctionType(old.__code__,scope,name,old.__defaults__,old.__closure__)
    globals()[name]=scope[name]
# Give the new operation the real owned output only for durable pre-gate failures.
class Operation:
    remaining=staticmethod(operation.base.remaining)
    @staticmethod
    def configure(binding,deadline,*,enabled=False):
        return operation.configure(binding,deadline,output=runtime['output'],enabled=enabled)
runtime={}
resolver=FunctionType(base.resolve_backend.__code__,dict(base.resolve_backend.__globals__,operation=Operation),'resolve_backend')
def resolve_backend(plan,output,deadline):
    runtime['output']=output
    return resolver(plan,output,deadline)
scope['resolve_backend']=resolve_backend
run=FunctionType(base.run.__code__,scope,'run',base.run.__defaults__,base.run.__closure__)
scope['run']=run
main=FunctionType(base.main.__code__,scope,'main',base.main.__defaults__,base.main.__closure__)
if __name__=='__main__':main()
