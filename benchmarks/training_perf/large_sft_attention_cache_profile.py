"""Diagnostic phase timings and exact frozen-VJP visitation after O caching."""
from contextlib import contextmanager
import inspect
import os
from types import FunctionType,MethodType,SimpleNamespace

try:
    from . import large_sft_attention_output_cache_run as parent
    from . import large_sft_group2_profile as events
except ImportError:
    import large_sft_attention_output_cache_run as parent
    import large_sft_group2_profile as events

ACTIVE_TIMER = None
REPORTS = []


@contextmanager
def phase_scope(policy,weights):
    global ACTIVE_TIMER
    assert ACTIVE_TIMER is None
    owner = weights.backend.owner
    function = inspect.getclosurevars(policy.text_model.layers[-1].mlp.down_proj.forward).nonlocals['function']
    assert function.__name__ == 'OwnerFixedBase'
    assert inspect.getclosurevars(function.forward).nonlocals['owner'] is owner
    original_binding = weights.backend.binding
    original_forward = owner.native._native_forward
    timer = events.Timings(owner.torch,weights)
    ACTIVE_TIMER = timer
    row = dict(objective=len(REPORTS),frozen_VJP_order=[],closed=False,instrumented=True,MFU_qualification=False)
    REPORTS.append(row)
    @contextmanager
    def leased(_backend,selected,current_weights):
        assert selected is function and current_weights is weights
        # Transport must validate and lease its fresh original class first.
        with original_binding(selected,current_weights) as stats:
            original_backward = function.__dict__['backward']
            assert isinstance(original_backward,staticmethod)
            def backward(ctx,incoming):
                spec = ctx.spec
                row['frozen_VJP_order'].append(dict(layer=spec['layer'],stem=spec['stem'].split('.')[-1],
                    shape=list(incoming.shape),owner_generation=ctx.owner_generation))
                with timer.region('frozen_VJP/'+spec['stem'].split('.')[-1]):
                    return original_backward.__func__(ctx,incoming)
            replacement_backward = staticmethod(backward)
            function.backward = replacement_backward
            try:yield stats
            finally:
                assert function.__dict__['backward'] is replacement_backward
                function.backward = original_backward
    replacement_binding = MethodType(leased,weights.backend)
    def forward(inputs,spec):
        with timer.region('frozen_forward_service/'+spec['stem'].split('.')[-1]):
            return original_forward(inputs,spec)
    weights.backend.binding = replacement_binding
    owner.native._native_forward = forward
    try:
        yield
        row['operations'] = timer.read()
        assert weights.backend.binding is replacement_binding
        assert owner.native._native_forward is forward
        weights.backend.binding = original_binding
        owner.native._native_forward = original_forward
        ACTIVE_TIMER = None
        row['closed'] = True
    finally:row['event_count'] = len(timer.events)


def factory(plan):
    provider = parent.factory(plan)
    def create(torch,*,enabled=False):
        core = provider.create(torch,enabled=enabled)
        for name in ['forward','vjp']:
            original = getattr(core,name)
            def operation(*args,_original=original,_name=name):
                if ACTIVE_TIMER is None:return _original(*args)
                kind = 'global' if args[-1] is None else 'local'
                with ACTIVE_TIMER.region('attention_core/'+kind+'/'+_name):return _original(*args)
            setattr(core,name,operation)
        return core
    return SimpleNamespace(**{**vars(provider),'create':create})


def make_run(*args):
    original_binding = parent.cache.binding
    @contextmanager
    def binding(policy,weights,plan):
        with original_binding(policy,weights,plan) as stats:
            with phase_scope(policy,weights):yield stats
    proxy = SimpleNamespace(**{**vars(parent.cache),'binding':binding})
    function = FunctionType(parent.make_run.__code__,{**vars(parent),'cache':proxy,'factory':factory},
        'make_run',parent.make_run.__defaults__)
    return function(*args)


def rank_main(plan,output):
    function = FunctionType(parent.rank_main.__code__,{**vars(parent),'make_run':make_run},'rank_main')
    try:return function(plan,output)
    finally:parent.base.write(output/f'rank{os.environ["LOCAL_RANK"]}.cache-phase-profile.json',REPORTS)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['phase_profile_after_cache'] is True
    reference = plan['cache_profile_control']
    assert parent.base.sha(reference['path']) == reference['sha256']
    control = parent.base.read(reference['path'])
    assert control['all_state_tensor_bytes_equal_control'] and control['total_state_tensors'] == 5280
    return plan


if __name__ == '__main__':
    group2 = parent.group1.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
