"""Bounded event profile of the actual fused norm/GELU/PDS stack; no MFU claim."""
from contextlib import contextmanager
import os
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_native_gelu_product_run as parent
    from . import large_sft_paired_mlp_profile as profiling
except ImportError:
    import large_sft_native_gelu_product_run as parent
    import large_sft_paired_mlp_profile as profiling

base=parent.base
paired_run=profiling.parent
score=paired_run.parent
events=profiling.events
mfu=parent.paired.group1.group2.parent.parent


def norm_provider(plan):
    # Match large_sft_activation_run.make_run's actual selection, including
    # its default-off Torch reductions. Do not infer from filenames.
    return mfu.native_norms if plan['norm_native_reductions'] else mfu.optimized.norms


def factory(plan):
    provider=score.factory(plan)
    def create(*args,**kwargs):
        core=provider.create(*args,**kwargs)
        for name in ('forward','vjp'):
            original=getattr(core,name)
            def measured(*args,_name=name,_original=original,**kwargs):
                timer=events.ACTIVE_TIMER
                if timer is None:return _original(*args,**kwargs)
                window=kwargs.get('window',args[-1])
                kind='global' if window is None else 'local'
                with timer.region('attention_core/'+kind+'/'+_name):return _original(*args,**kwargs)
            setattr(core,name,measured)
        return core
    return SimpleNamespace(**{**vars(provider),'create':create})


@contextmanager
def scoped(plan):
    old_scope,old_phase=paired_run.scoped_binding,events.phase_scope
    norm=norm_provider(plan)
    old_make,old_binding=score.make_run,norm.binding
    @contextmanager
    def phase(policy,weights):
        with old_phase(policy,weights):
            timer=events.ACTIVE_TIMER
            restores=[]
            for module in policy.modules():
                if not hasattr(module,'_actor_eager_norm_stem'):continue
                original=module.forward
                label='D'+str(module.weight.numel()) if module.with_scale else 'unweighted'
                replacement=timer.wrap(original,'norm_forward/'+label)
                module.forward=replacement
                restores.append((module,original,replacement))
            assert len(restores)==421
            try:yield
            finally:
                for module,original,replacement in reversed(restores):
                    assert module.forward is replacement
                    module.forward=original
    @contextmanager
    def binding(plan):
        with old_scope(plan),profiling.profile_binding(plan):yield
    def vjp(torch,x,w,g):
        timer=events.ACTIVE_TIMER
        if timer is None:return norm.vjp(torch,x,w,g)
        with timer.region(f'norm_VJP/D{x.shape[-1]}-weighted{int(w is not None)}'):
            return norm.vjp(torch,x,w,g)
    create=FunctionType(norm.create.__code__,{**norm.create.__globals__,'vjp':vjp},'create')
    create.__kwdefaults__=dict(norm.create.__kwdefaults__)
    selected_binding=FunctionType(old_binding.__code__,{**old_binding.__globals__,'create':create},'binding')
    selected_binding.__kwdefaults__=dict(old_binding.__kwdefaults__)
    changed=FunctionType(old_make.__code__,{**old_make.__globals__,'factory':factory},
        old_make.__name__,old_make.__defaults__,old_make.__closure__)
    paired_run.scoped_binding=binding;events.phase_scope=phase
    score.make_run=changed;norm.binding=selected_binding
    try:yield
    finally:
        assert paired_run.scoped_binding is binding and events.phase_scope is phase
        assert score.make_run is changed and norm.binding is selected_binding
        paired_run.scoped_binding=old_scope;events.phase_scope=old_phase
        score.make_run=old_make;norm.binding=old_binding


def rank_main(plan,output):
    try:
        with scoped(plan):result=parent.rank_main(plan,output)
        assert len(events.REPORTS)==2 and all(r['closed'] for r in events.REPORTS)
        for row in events.REPORTS:
            assert any(x['label'].startswith('norm_VJP/') for x in row['operations'])
            assert any(x['label'].startswith('norm_forward/') for x in row['operations'])
        return result
    finally:base.write(output/f'rank{os.environ["LOCAL_RANK"]}.native-norm-phase-profile.json',events.REPORTS)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['native_norm_phase_profile'] is True
    assert plan['norm_native_reductions'] is False, 'Profile the actual current Triton control'
    return plan


if __name__=='__main__':
    group2=parent.paired.group1.group2
    main=FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
