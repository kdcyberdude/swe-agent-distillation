"""Preserve native first-wave diagnostic; permit its original no-grad eval audit."""
import ast, inspect, sys
from pathlib import Path
from types import FunctionType, SimpleNamespace

prior=__import__('baseline32k-large-grpo-cycle-cost-screen-worker-v5')
HERE,ROOT=prior.HERE,prior.ROOT
ENTRY=Path(__file__).resolve()
PREP=HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v6.json'
AP=HERE/'baseline32k-large-grpo-cycle-cost-screen-admitted-v6.json'
operation,validate_plan=prior.operation,prior.validate_plan
capacity_namespace=dict(prior.capacity_namespace,ENTRY=ENTRY,PREP=PREP,AP=AP)
for name,value in prior.capacity_namespace.items():
    if isinstance(value,FunctionType) and value.__globals__ is prior.capacity_namespace:
        function=FunctionType(value.__code__,capacity_namespace,value.__name__,value.__defaults__,value.__closure__)
        function.__kwdefaults__=value.__kwdefaults__;capacity_namespace[name]=function
capacity=SimpleNamespace(**capacity_namespace)
admission,queue_sources,rank_leases=capacity.admission,capacity.queue_sources,capacity.rank_leases
require,read,sha=capacity.require,capacity.read,capacity.sha
write=prior.write
routed_screen,screen_source,new_call,call=prior.routed_screen,prior.screen_source,prior.new_call,prior.call
routed_parity,parity_source,new_signature,signature,receipt=prior.routed_parity,prior.parity_source,prior.new_signature,prior.signature,prior.receipt
parity_receipt,scoped_parity,screen,canonical_first=prior.parity_receipt,prior.scoped_parity,prior.screen,prior.canonical_first

def load(path,name):
    module=prior.load(path,name)
    if Path(path)==HERE/'baseline32k-large-unused-kv-v1.py':
        source=inspect.getsource(module.binding.__wrapped__)
        before='or not model.training or any('
        after='or (not model.training and _baseline32k_grad_enabled()) or any('
        require(source.count(before)==1,'Exact original unused-KV eval guard')
        revised=source.replace(before,after,1)
        require(revised.replace(after,before,1)==source,'Complete original unused-KV binding inverse')
        namespace=dict(vars(module),_baseline32k_grad_enabled=lambda:sys.modules['torch'].is_grad_enabled())
        exec(compile(ast.parse(revised),str(ENTRY)+':no_grad_eval_unused_KV','exec'),namespace)
        module.binding=namespace['binding']
        module.original_binding_source,module.routed_binding_source=source,revised
        module.before_guard,module.after_guard=before,after
    return module

namespace=dict(prior.namespace,ENTRY=ENTRY,PREP=PREP,AP=AP,capacity=capacity,
    admission=admission,queue_sources=queue_sources,rank_leases=rank_leases,
    require=require,read=read,write=write,sha=sha,load=load)
run=FunctionType(prior.run.__code__,namespace,prior.run.__name__)
main=FunctionType(prior.main.__code__,dict(prior.main.__globals__,run=run,admission=admission,require=require),prior.main.__name__)
if __name__=='__main__':main()
