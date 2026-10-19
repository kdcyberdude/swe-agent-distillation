"""CPU foundation for fresh seeds7/11 and a complete common600 interval.

Reuse the fresh recipe, completion observer and original update arithmetic.
Stop at the first completed update covering600seconds on every rank, bounded
by20 updates. This is not a launch entrypoint: a closed pilot, matched quality,
new plan/controller admission and actual GPU validation are still required.
"""
import inspect
import textwrap
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_fresh_model as parent
    from . import large_sft_current_packet_completion as completion
    from . import large_sft_sustained_progress as progress
except ImportError:
    import large_sft_fresh_model as parent
    import large_sft_current_packet_completion as completion
    import large_sft_sustained_progress as progress

MAX_UPDATES=progress.MAX_UPDATES


def reference(plan,repetition):
    assert plan['seed'] in (7,11) and type(repetition) is int and 0<=repetition<=MAX_UPDATES
    return plan['first_gradient_reference'] if plan['seed']==7 and repetition<2 else None


def trajectory(scope):
    parent.trajectory(scope)
    row=scope['report']['gradient_trajectory_diagnostics'][-1]
    if scope['reference'] is None:
        row['reference_scope']='No matched retained native norm for this seed/update; diagnostic only.'


def materialize_source():
    namespace=parent.worker.__globals__['materialize'].__globals__
    original=namespace['corrected_source'](inspect.getsource(namespace['parent'].materialize))
    before='manual_seed(7)';after='manual_seed(_initialization_seed)'
    assert original.count(before)==1
    changed=original.replace(before,after,1);assert changed.replace(after,before,1)==original
    return changed


def materialize(torch,policy,native,old,rank,stage_index,*,seed):
    assert type(seed) is int and seed in (7,11)
    original=parent.worker.__globals__['materialize'];initialize=original.__globals__['_materialize']
    namespace={**initialize.__globals__,'_initialization_seed':seed}
    exec(compile(materialize_source(),__file__+':same_checkpoint_first_initializer_explicit_seed','exec'),namespace)
    checked=FunctionType(original.__code__,{**original.__globals__,'_materialize':namespace['materialize']},'materialize')
    return checked(torch,policy,native,old,rank,stage_index)


native_overlap=parent.parent.Overlap


def close_source():
    original=textwrap.dedent(inspect.getsource(native_overlap.close))
    before='self.repetition==2 and not self.events';after='1<=self.repetition<=20 and not self.events'
    assert original.count(before)==1
    changed=original.replace(before,after,1);assert changed.replace(after,before,1)==original
    return changed


namespace=dict(native_overlap.close.__globals__)
exec(compile(close_source(),__file__+':same_resource_close_after_bounded_common_interval','exec'),namespace)
close_native=namespace['close']


class Overlap(native_overlap):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.packet_completion=completion.Binding(self,parent.parent.parent.STAGES)

    def close(self):
        result=close_native(self)
        self.packet_completion_report=self.packet_completion.finish()
        return result


native_execution=parent.worker.__globals__['_make_execution']
make_execution=FunctionType(native_execution.__code__,{**native_execution.__globals__,
    'training':SimpleNamespace(**{**vars(native_execution.__globals__['training']),'Overlap':Overlap})},'make_execution')


def record_profile(scope):
    report=scope['report'];repetition=scope['repetition']
    report.setdefault('stage_service_profiles',[]).append(scope['execution'].collect(repetition))
    report.setdefault('selective_VJP_dispatch_by_update',[]).append(dict(repetition=repetition,**scope['vjp_stats']))
    report['per_update_owned_gradient_tensor_exports']=False


SEAMS=[
    ("        report['checkpoint_layer_scalars']=materialize(torch,policy,native,old,rank,stage_index)",
     "        report['checkpoint_layer_scalars']=_materialize(torch,policy,native,old,rank,stage_index,seed=plan['seed'])"),
    ('            for repetition in range(3):','            for repetition in range(21):'),
    (parent.AFTER,'                reference=_reference(plan,repetition)'),
    ('                del received',
     '                del received\n'
     "                if repetition and _completed_update(locals()):break"),
    ("        report['overlap_cleanup']=execution.close()",
     "        report['overlap_cleanup']=execution.close()\n        report['packet_completion']=execution.packet_completion_report"),
    ('report.update(complete=True,cleanup_complete=True,optimizer_steps=2)',
     'report.update(complete=True,cleanup_complete=True,optimizer_steps=repetition)'),
]


def source():
    original=parent.source();changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


namespace={**parent.worker.__globals__,'_make_execution':make_execution,'_materialize':materialize,
    '_reference':reference,'_record_trajectory':trajectory,'_record_stage_profile':record_profile,
    '_completed_update':progress.completed_update,'__doc__':__doc__}
exec(compile(source(),__file__+':same_updates_until_complete_common600','exec'),namespace)
worker=namespace['rank_main']
owned_rank=FunctionType(parent.owned_rank.__code__,{**parent.owned_rank.__globals__,'_worker':worker},'rank_main')
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'owned_rank':owned_rank},'rank_main')
