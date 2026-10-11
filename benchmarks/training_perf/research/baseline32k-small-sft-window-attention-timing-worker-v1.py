"""Original local8166 seven-FD worker; only earned-agreement timing route."""
from pathlib import Path
from types import FunctionType

old=__import__('baseline32k-small-sft-window-attention-worker-v1')
screen=__import__('baseline32k-small-sft-window-attention-timing-operation-v1')
HERE,ROOT,native=old.HERE,old.ROOT,old.native
require,read,write,sha,stable_stat,private=old.require,old.read,old.write,old.sha,old.stable_stat,old.private
PREFIX='baseline32k-small-sft-window-attention-timing-'
ENTRY=Path(__file__).resolve();PREP=HERE/(PREFIX+'PREP-v1.json');AP=HERE/(PREFIX+'admitted-v1.json')
EXECUTION=old.EXECUTION
original_validate=FunctionType(old.validate_plan.__code__,dict(old.validate_plan.__globals__,screen=screen),'original_validate')


def validate_plan(prep,plan):
    original_validate(prep,plan)
    require(plan['earned_native_agreement']==screen.EVIDENCE and plan['same_payload_sha256']==screen.PAYLOAD_SHA
        and plan['absolute_FP32_qualification_held'] is True and plan['reference_rerun'] is False,
        'Only earned same-input native-agreement timing; preserve absolute qualification hold')
    prior=screen.earned()
    require(prior['fixture_manifest']==plan['fixture_manifest'],'Exact same earlier fixture metadata')
    return plan


scope=dict(old.run.__globals__,AP=AP,PREP=PREP,ENTRY=ENTRY,EXECUTION=EXECUTION,
    operation=screen,validate_plan=validate_plan,__file__=__file__,__doc__=__doc__)
for name in ('admission','queue_sources','identity_gate','run','main'):
    function=getattr(old,name)
    scope[name]=FunctionType(function.__code__,scope,name,function.__defaults__,function.__closure__)
    globals()[name]=scope[name]
run.source_inverse_verified=True
if __name__=='__main__':main()
