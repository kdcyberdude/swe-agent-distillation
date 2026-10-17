"""Bounded group1 native worker with actual frozen-linear gradient capture."""
from contextlib import contextmanager
import os
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_group1_run as parent
    from . import large_sft_vjp_capture as capture
except ImportError:
    import large_sft_group1_run as parent
    import large_sft_vjp_capture as capture

base = parent.base
OBJECTIVES = {}


@contextmanager
def mlp_binding(policy,torch,weights,*,enabled=False):
    output = Path(os.environ['LARGE_SFT_VJP_CAPTURE_OUTPUT'])
    rank = int(os.environ['LOCAL_RANK'])
    key = (str(output),rank)
    cycle = OBJECTIVES.get(key,0)
    OBJECTIVES[key] = cycle+1
    with parent.mlp_binding(policy,torch,weights,enabled=enabled) as stats, \
            capture.binding(policy,torch,weights,output,rank,objective_index=cycle,enabled=enabled) as captured:
        stats['actual_linear_VJP_capture'] = captured
        yield stats


def make_run(*args):
    function = FunctionType(parent.make_run.__code__,{**vars(parent),'mlp_binding':mlp_binding},'make_run')
    return function(*args)


def rank_main(plan,output):
    os.environ['LARGE_SFT_VJP_CAPTURE_OUTPUT'] = str(output)
    function = FunctionType(parent.rank_main.__code__,{**vars(parent),'make_run':make_run},'rank_main')
    return function(plan,output)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['capture_actual_linear_VJP'] is True
    assert plan['mode'] == 'pilot' and plan['updates'] == 2
    return plan


if __name__ == '__main__':
    main = FunctionType(parent.group2.main.__code__,{**vars(parent.group2),
        'rank_main':rank_main,'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
