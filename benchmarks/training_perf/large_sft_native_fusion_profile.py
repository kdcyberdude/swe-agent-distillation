"""Bounded CUDA-event phase profile of the byte-identical native fusion pilot.

Nested regions overlap. Instrumented timing cannot qualify an MFU milestone.
"""
from contextlib import contextmanager
import os
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_native_fusion_run as parent
    from . import large_sft_group2_profile as events
except ImportError:
    import large_sft_native_fusion_run as parent
    import large_sft_group2_profile as events

ACTIVE = None


def wrap_core(core):
    for name in ('forward','vjp'):
        original = getattr(core,name)
        def measured(*args,_original=original,_name=name,**kwargs):
            if ACTIVE is None:return _original(*args,**kwargs)
            kind = 'global' if kwargs.get('window',args[-1] if args else None) is None else 'local'
            with ACTIVE.region('attention_core/'+kind+'/'+_name):
                return _original(*args,**kwargs)
        setattr(core,name,measured)
    return core


def factory(plan):
    provider = parent.factory(plan)
    original = provider.create
    def create(*args,**kwargs):return wrap_core(original(*args,**kwargs))
    return SimpleNamespace(**{**vars(provider),'create':create})


def saved_provider(indices):
    group1 = parent.parent.parent
    provider = group1.saved_provider(indices)
    original = provider.binding
    @contextmanager
    def binding(policy,weights,*,enabled=False):
        global ACTIVE
        assert ACTIVE is None
        def timer(torch,current_weights):
            global ACTIVE
            ACTIVE = events.Timings(torch,current_weights)
            return ACTIVE
        scope = contextmanager(FunctionType(events.profile_scope.__wrapped__.__code__,
            {**vars(events),'Timings':timer},'profile_scope'))
        try:
            with original(policy,weights,enabled=enabled) as stats:
                with scope(policy,weights,Path(os.environ['LARGE_SFT_PHASE_OUTPUT'])):
                    yield stats
        finally:ACTIVE = None
    provider.binding = binding
    return provider


def make_run(*args):
    heterogeneous = parent.parent
    group1 = SimpleNamespace(**{**vars(heterogeneous.parent),'saved_provider':saved_provider})
    selected = SimpleNamespace(**{**vars(heterogeneous),'parent':group1})
    function = FunctionType(parent.make_run.__code__,{**vars(parent),'parent':selected,'factory':factory},
        'make_run',parent.make_run.__defaults__)
    return function(*args)


def rank_main(plan,output):
    os.environ['LARGE_SFT_PHASE_OUTPUT'] = str(output)
    function = FunctionType(parent.rank_main.__code__,{**vars(parent),'make_run':make_run},'rank_main')
    return function(plan,output)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['profile_native_fusion_phases'] is True
    return plan


if __name__ == '__main__':
    group2 = parent.parent.parent.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
