"""Original TRAIN7 epoch2 execution with fresh journal service/admission routes."""
from pathlib import Path
from types import FunctionType
import grpo31_TRAIN7_supervisor_v3_resume_20261008 as prior
import grpo31_TRAIN7_action_journal_service_resume_20261009_v5 as service

HERE=Path(__file__).resolve().parent
PREFIX='grpo31-TRAIN7-epoch2-action-journal-retry-resume-20261009'
PREPARATION=HERE/(PREFIX+'-preparation-v5.json')
ADMITTED=HERE/(PREFIX+'-admitted-plan-v5.json')


def prepared(epoch):
    if epoch!=2:raise ValueError('Only original earned-prefix2 pending epoch2')
    namespace=prior.prepared(epoch)
    namespace.update(__file__=str(Path(__file__).resolve()),PREPARATION=PREPARATION,service=service)
    old=prior.prior.names(2)+'-admitted-plan-v4.json';new=ADMITTED.name
    count=0
    for name,function in list(namespace.items()):
        if not isinstance(function,FunctionType) or function.__globals__ is not namespace:continue
        constants=tuple(new if x==old else x for x in function.__code__.co_consts)
        count+=function.__code__.co_consts.count(old)
        code=function.__code__.replace(co_consts=constants)
        inverse=code.replace(co_consts=tuple(old if x==new else x for x in constants))
        if inverse!=function.__code__:raise ValueError('Original supervisor metadata route inverse failed')
        bound=FunctionType(code,namespace,function.__name__,function.__defaults__,function.__closure__)
        bound.__kwdefaults__=function.__kwdefaults__;namespace[name]=bound
    if count!=1:raise ValueError('Exactly one original queue admission route')
    namespace['_journal_supervisor_inverse_seams']={'admitted_plan':count,'service_namespace_only':True,
        'original_earned_prefix_lifetime_cleanup_episode_model_q_math_bodies_unchanged':True}
    return namespace


def main():
    # The original capacity CLI uses prepared(0), although this fresh service
    # belongs to the earned epoch-2 suffix. Change that one branch's constant;
    # prepared() still rejects every episode epoch except 2.
    original=prior.prior.prior.main
    if sum(type(x) is int and x==0 for x in original.__code__.co_consts)!=1:
        raise ValueError('Exactly one original capacity epoch constant')
    constants=tuple(2 if type(x) is int and x==0 else x for x in original.__code__.co_consts)
    code=original.__code__.replace(co_consts=constants)
    inverse=code.replace(co_consts=tuple(0 if type(x) is int and x==2 else x for x in constants))
    if inverse!=original.__code__ or code.co_code!=original.__code__.co_code:
        raise ValueError('Exact original CLI inverse outside capacity epoch route')
    namespace=dict(original.__globals__,prepared=prepared)
    function=FunctionType(code,namespace,original.__name__,original.__defaults__,original.__closure__)
    function.__kwdefaults__=original.__kwdefaults__
    return function()


if __name__=='__main__':main()
