"""Centered local online forward atop the bounded heterogeneous VJP worker."""
import os
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_heterogeneous_run as parent
    from . import large_sft_centered_dual_forward as local
except ImportError:
    import large_sft_heterogeneous_run as parent
    import large_sft_centered_dual_forward as local

base = parent.base


def factory(plan):
    provider = parent.attention.factory(plan)
    original_create = provider.create
    def create(torch,*,enabled=False):
        core = original_create(torch,enabled=enabled)
        online = local.create(torch,enabled=enabled)
        original_forward,original_close = core.forward,core.close
        def forward(q,k,v,window):
            return (online.forward(q,k,v,window) if window == 1024
                    else original_forward(q,k,v,window))
        def close(*,failed=False):
            original_close(failed=failed)
            output = Path(os.environ['LARGE_SFT_HETEROGENEOUS_OUTPUT'])
            base.write(output/f'rank{os.environ["LOCAL_RANK"]}.centered-local-forward.json',dict(
                **online.ledger,failed_scope=failed,global_forward_unchanged=True,VJPs_unchanged=True))
        core.forward,core.close = forward,close
        core.candidate_arithmetic += '; centered dual online local forward, nativeglobalforward/allcurrentVJPs'
        return core
    return SimpleNamespace(**{**vars(provider),'create':create})


def render_factory(source,profile=False):
    source,seams = parent.render_factory(source,profile)
    before = "'Prospective first-gradient5percent gate'"
    after = "f'Prospective first-gradient5percent gate: actual={norm}, expected={plan[\"first_gradient_reference\"]}'"
    return source,[(a,b.replace(before,after),n) for a,b,n in seams]


def make_run(*args):
    provider = SimpleNamespace(**{**vars(parent.attention),'factory':factory})
    function = FunctionType(parent.make_run.__code__,{**vars(parent),'attention':provider,
        'render_factory':render_factory},'make_run',parent.make_run.__defaults__)
    return function(*args)


def rank_main(*args):
    function = FunctionType(parent.rank_main.__code__,{**vars(parent),'make_run':make_run},'rank_main')
    return function(*args)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['centered_local_forward'] is True
    assert plan['capture_actual_linear_VJP'] is True
    return plan


if __name__ == '__main__':
    group2 = parent.parent.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
