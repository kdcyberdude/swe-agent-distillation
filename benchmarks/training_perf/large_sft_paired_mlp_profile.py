"""Diagnostic phase timings of paired MLP and the exact cached attention stack.

CUDA event spans include host launch gaps. Regions overlap; instrumented
times do not qualify throughput, useful MFU or training quality.
"""
from contextlib import contextmanager
from types import FunctionType,SimpleNamespace
import os

try:
    from . import large_sft_paired_mlp_run as parent
    from . import large_sft_attention_cache_profile as events
except ImportError:
    import large_sft_paired_mlp_run as parent
    import large_sft_attention_cache_profile as events

base = parent.base


def factory(plan):
    provider = parent.parent.factory(plan)
    def create(*args,**kwargs):
        core = provider.create(*args,**kwargs)
        for name in ('forward','vjp'):
            original = getattr(core,name)
            def measured(*args,_original=original,_name=name,**kwargs):
                timer = events.ACTIVE_TIMER
                if timer is None:return _original(*args,**kwargs)
                window = kwargs.get('window',args[-1])
                kind = 'global' if window is None else 'local'
                with timer.region('attention_core/'+kind+'/'+_name):return _original(*args,**kwargs)
            setattr(core,name,measured)
        return core
    return SimpleNamespace(**{**vars(provider),'create':create})


@contextmanager
def profile_binding(plan):
    original = parent.mlp.group1.mlp_binding
    objectives = []
    @contextmanager
    def binding(policy,torch,weights,*,enabled=False):
        index = len(objectives)
        objectives.append(index)
        with original(policy,torch,weights,enabled=enabled) as stats:
            if index == 0:
                yield stats
                return
            # Enter after the paired scope so transport can install its fresh
            # native guard, then paired specialization, then timing wrapper.
            with events.phase_scope(policy,weights):
                timer = events.ACTIVE_TIMER
                restores = []
                def replace(obj,name,label):
                    prior = getattr(obj,name)
                    replacement = timer.wrap(prior,label)
                    setattr(obj,name,replacement)
                    restores.append((obj,name,prior,replacement))
                replace(weights.backend.owner,'decode_weight','decode_weight')
                prior_begin = weights.begin
                def begin(phase,*args,**kwargs):
                    with timer.region('weights_begin/'+phase):return prior_begin(phase,*args,**kwargs)
                weights.begin = begin
                restores.append((weights,'begin',prior_begin,begin))
                replace(weights,'retire','weights_retire')
                for layer in policy.text_model.layers:
                    replace(layer.mlp,'forward','whole_MLP_module')
                try:yield stats
                finally:
                    for obj,name,prior,replacement in reversed(restores):
                        assert getattr(obj,name) is replacement
                        setattr(obj,name,prior)
    parent.mlp.group1.mlp_binding = binding
    try:yield
    finally:
        assert parent.mlp.group1.mlp_binding is binding
        parent.mlp.group1.mlp_binding = original


def rank_main(plan,output):
    module = parent.parent
    original = module.make_run
    replacement = FunctionType(original.__code__,{**original.__globals__,'factory':factory},
        original.__name__,original.__defaults__,original.__closure__)
    module.make_run = replacement
    try:
        with parent.scoped_binding(plan),profile_binding(plan):result = module.rank_main(plan,output)
        assert len(parent.mlp.REPORTS) == 3 and all(r['closed'] and not r['failed'] for r in parent.mlp.REPORTS)
        assert len(events.REPORTS) == 2 and all(r['closed'] for r in events.REPORTS)
        return result
    finally:
        assert module.make_run is replacement
        module.make_run = original
        rank = os.environ['LOCAL_RANK']
        base.write(output/f'rank{rank}.paired-MLP.json',parent.mlp.REPORTS)
        base.write(output/f'rank{rank}.paired-phase-profile.json',events.REPORTS)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['paired_MLP_phase_profile'] is True
    return plan


if __name__ == '__main__':
    group2 = parent.mlp.group1.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
