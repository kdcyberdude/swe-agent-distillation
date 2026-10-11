"""Reuse the actual controller-prefix regression on fresh worker4 source paths."""
from types import CodeType, FunctionType

prior = __import__('baseline32k-large-grpo-cycle-cost-screen-CPUproof-v3')
replacements = {
    'baseline32k-large-grpo-cycle-cost-screen-worker-v3': 'baseline32k-large-grpo-cycle-cost-screen-worker-v4',
    'baseline32k-large-grpo-cycle-cost-screen-controller-v3': 'baseline32k-large-grpo-cycle-cost-screen-controller-v4',
    'baseline32k-large-grpo-cycle-cost-screen-root-v3': 'baseline32k-large-grpo-cycle-cost-screen-root-v4',
    'AP3_admission_fixture': 'AP4_admission_fixture',
    'exact_ENTRY3_PREP3_AP3_WORKER3_private_namespace_routes': 'exact_ENTRY4_PREP4_AP4_WORKER4_private_namespace_routes',
    'original_cost_controller_interface_CPUproof_v3': 'original_cost_controller_interface_CPUproof_v4',
    'actual_worker3_source_loaded': 'actual_worker4_source_loaded',
}


def routed(code):
    def value(item):
        if isinstance(item,CodeType):return routed(item)
        if isinstance(item,tuple):return tuple(value(part) for part in item)
        return replacements.get(item,item) if isinstance(item,str) else item
    return code.replace(co_consts=tuple(value(item) for item in code.co_consts))


main=FunctionType(routed(prior.main.__code__),dict(vars(prior),__file__=__file__),prior.main.__name__)
if __name__=='__main__':main()
