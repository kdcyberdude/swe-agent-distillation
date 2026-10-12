"""Metadata-key retry of the unchanged current32K seven-FD diagnostic."""
from pathlib import Path
from types import FunctionType

prior=__import__('baseline32k-small-sft-window32k-diagnostic-worker-v1')
HERE,ROOT,native=prior.HERE,prior.ROOT,prior.native
require,read,write,sha,stable_stat,private,restore=(getattr(prior,n) for n in
    ('require','read','write','sha','stable_stat','private','restore'))
PREFIX=prior.PREFIX
ENTRY=Path(__file__).resolve();PREP=HERE/(PREFIX+'PREP-v2.json');AP=HERE/(PREFIX+'admitted-v2.json')
EXECUTION,operation,validate_plan=prior.EXECUTION,prior.operation,prior.validate_plan
dense_incoming_stride=prior.dense_incoming_stride
old=prior.old
require(prior.after.count("meta['strides']")==1,'One actual failed QKV metadata lookup')
after=prior.after.replace("meta['strides']","meta['original_strides']",1)
edits=[(before,after if before==old.before else replacement) for before,replacement in prior.edits]
scope=dict(prior.scope,AP=AP,PREP=PREP,ENTRY=ENTRY,__file__=__file__,__doc__=__doc__)
for name in ('admission','queue_sources','identity_gate'):
    function=getattr(old.old,name)
    scope[name]=FunctionType(function.__code__,scope,name,function.__defaults__,function.__closure__)
    globals()[name]=scope[name]
run=private(old.old.run,edits,scope);scope['run']=run
main=FunctionType(prior.main.__code__,scope,'main')
if __name__=='__main__':main()
