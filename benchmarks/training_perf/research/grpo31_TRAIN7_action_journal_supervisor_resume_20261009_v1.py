"""Original TRAIN7 epoch2 execution with fresh journal service/admission routes."""
from pathlib import Path
from types import FunctionType
import grpo31_TRAIN7_supervisor_v3_resume_20261008 as prior
import grpo31_TRAIN7_action_journal_service_resume_20261009_v1 as service

HERE=Path(__file__).resolve().parent
PREFIX='grpo31-TRAIN7-epoch2-action-journal-retry-resume-20261009'
PREPARATION=HERE/(PREFIX+'-preparation-v1.json')
ADMITTED=HERE/(PREFIX+'-admitted-plan-v1.json')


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
    namespace=dict(prior.prior.main.__globals__,prepared=prepared)
    function=FunctionType(prior.prior.main.__code__,namespace,prior.prior.main.__name__,prior.prior.main.__defaults__,prior.prior.main.__closure__)
    function.__kwdefaults__=prior.prior.main.__kwdefaults__
    return function()


if __name__=='__main__':main()
