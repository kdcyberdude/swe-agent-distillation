"""CPU-tested worker foundation for thirteen measured updates and seeds7/11.

Keep current training arithmetic and caps; observe completed native packets,
retain genuine finite/Adam evidence and avoid per-update tensor exports. New
plan/controller/readout admission and actual GPU validation are still required.
This module is not a launch entrypoint or a sustained-performance claim.
"""
import inspect
import math
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_extra_MLP_pipeline as parent
    from . import large_sft_current_packet_completion as completion
except ImportError:
    import large_sft_extra_MLP_pipeline as parent
    import large_sft_current_packet_completion as completion

UPDATES=13


def reference(plan,repetition):
    assert plan['seed'] in (7,11) and type(repetition) is int and 0<=repetition<=UPDATES
    return plan['reference_gradient_norms'][repetition] if plan['seed']==7 and repetition<3 else None


def record_trajectory(scope):
    if scope['reference'] is not None:return parent._worker.__globals__['_record_trajectory'](scope)
    norm=scope['norm'];assert math.isfinite(norm) and norm>0
    scope['report'].setdefault('gradient_trajectory_diagnostics',[]).append(dict(
        repetition=scope['repetition'],actual_norm=norm,reference_norm=None,relative_error=None,
        original_limit=.05,original_gate_passed=None,original_first_reference=None,
        original_first_gate_passed=None,diagnostic_only=True,matched_native_reference_available=False))
    scope['report']['quality_qualification_user_decision']=scope['plan']['quality_qualification_user_decision']


def materialize_source():
    scope=parent._worker.__globals__['materialize'].__globals__
    original=scope['corrected_source'](inspect.getsource(scope['parent'].materialize))
    return parent.placement.replace(original,[('manual_seed(7)','manual_seed(_initialization_seed)')])


def materialize(torch,policy,native,old,rank,stage_index,*,seed):
    assert type(seed) is int and seed in (7,11)
    original=parent._worker.__globals__['materialize']
    initialize=original.__globals__['_materialize']
    scope={**initialize.__globals__,'_initialization_seed':seed}
    exec(compile(materialize_source(),__file__+':same_initializer_explicit_seed','exec'),scope)
    checked=FunctionType(original.__code__,{**original.__globals__,'_materialize':scope['materialize']},'materialize')
    return checked(torch,policy,native,old,rank,stage_index)


def close_source():
    original=inspect.getsource(parent.parent.training.Overlap.close)
    # Dedent without changing the guarded body or native resource retirement.
    import textwrap
    return parent.placement.replace(textwrap.dedent(original),[
        ('self.repetition==2 and not self.events','self.repetition==13 and not self.events')])


scope=dict(parent.parent.training.Overlap.close.__globals__)
exec(compile(close_source(),__file__+':native_close_after_thirteen_updates','exec'),scope)
close_native=scope['close']


class Overlap(parent.parent.Overlap):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.packet_completion=completion.Binding(self,parent.native.STAGES)

    def close(self):
        result=close_native(self)
        self.packet_completion_report=self.packet_completion.finish()
        return result


make_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,
    'training':SimpleNamespace(**{**vars(parent.parent.training),'Overlap':Overlap})},'make_execution')


def record_profile(scope):
    execution=scope['execution'];report=scope['report'];repetition=scope['repetition']
    report.setdefault('stage_service_profiles',[]).append(execution.collect(repetition))
    report.setdefault('selective_VJP_dispatch_by_update',[]).append(dict(repetition=repetition,**scope['vjp_stats']))
    report['per_update_owned_gradient_tensor_exports']=False


def source():
    return parent.placement.replace(parent.native.source(),[
        ("        report['checkpoint_layer_scalars']=materialize(torch,policy,native,old,rank,stage_index)",
         "        report['checkpoint_layer_scalars']=_materialize(torch,policy,native,old,rank,stage_index,seed=plan['seed'])"),
        ('            for repetition in range(3):','            for repetition in range(14):'),
        ("                reference=plan['reference_gradient_norms'][repetition]",
         '                reference=_reference(plan,repetition)'),
        ("        report['overlap_cleanup']=execution.close()",
         "        report['overlap_cleanup']=execution.close()\n        report['packet_completion']=execution.packet_completion_report"),
        ('report.update(complete=True,cleanup_complete=True,optimizer_steps=2)',
         'report.update(complete=True,cleanup_complete=True,optimizer_steps=13)'),
    ])


scope={**parent._worker.__globals__,'_make_execution':make_execution,
    '_materialize':materialize,'_reference':reference,'_record_trajectory':record_trajectory,
    '_record_stage_profile':record_profile,'__doc__':__doc__}
exec(compile(source(),__file__+':same_objective_thirteen_actual_updates','exec'),scope)
worker=scope['rank_main']
rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':worker},'rank_main')
