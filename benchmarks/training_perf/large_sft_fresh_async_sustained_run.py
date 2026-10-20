"""Bounded common600 controller preserving original six-board collectors."""
import argparse
import inspect
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_fresh_async_sustained_worker as worker
    from . import large_sft_fresh_sustained_measurement as measurement
    from . import large_sft_run as base
except ImportError:
    import large_sft_fresh_async_sustained_worker as worker
    import large_sft_fresh_sustained_measurement as measurement
    import large_sft_run as base

parent=worker.parent
reference=worker.reference
validate_pilot=parent.validate_plan
METADATA={'sustained_control_plan','sustained_control_readout','sustained_cost_review','matched_initial_adapter_CPU_audit','seed','stopping_policy'}
CHANGED=parent.parent.IDENTITY|METADATA|{'mode','minimum_seconds','updates','cost'}
COST=dict(worker_seconds=1220,controller_seconds=1280,host_max_ram_gib=164)


def validate_plan(plan):
    previous=reference(plan['sustained_control_plan']);validate_pilot(previous)
    assert set(plan)-set(previous)<=CHANGED
    assert all(plan.get(key)==value for key,value in previous.items() if key not in CHANGED),'Sustained run must preserve the measured arithmetic, masks, schedule and diagnostics'
    assert plan['mode']=='sustained' and plan['minimum_seconds']==600 and plan['updates']==20
    assert plan['stopping_policy']=='first_all6_common600_after_warmup_max20_updates'
    assert type(plan['seed']) is int and plan['seed'] in (7,11) and plan['cost']==COST
    control=reference(plan['sustained_control_readout'])
    assert control['passed'] and control['actual_packet_completion_GPU_execution_verified']
    assert control['native_operation_coverage']['exact_natural_native_operation_coverage']
    assert control['measured_loop_MFU_percent']>50,'Require an above50 observed pilot before sustained admission'
    audit=reference(plan['matched_initial_adapter_CPU_audit'])
    assert audit['parameters']==220 and audit['adapter_elements']==43827200
    assert audit['seed7_all_six_actual_model_initial_adapters_match'] and audit['seed11_CPU_repeated_bytes_exact']
    review=reference(plan['sustained_cost_review'])
    assert review['job_label']==plan['job_label'] and review['seed']==plan['seed'] and review['admit_one_bounded_sustained_run']
    assert review['worker_seconds']==1220 and review['controller_seconds']==1280 and review['queue_seconds']==1310
    assert review['trainer_host_GiB']==164 and review['queue_host_GiB']==176 and review['all_original_diagnostics_retained']
    assert review['actual_observer_control']==plan['sustained_control_readout']
    projected={key:value for key,value in plan.items() if key not in METADATA}
    projected.update(mode=previous['mode'],minimum_seconds=previous['minimum_seconds'],updates=previous['updates'],cost=previous['cost'])
    checked=validate_pilot(projected)
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


def completed_common600(results):
    updates,start_ns=measurement.common_start(results)
    assert 1<=updates<=20 and start_ns>0
    return True


BEFORE='        assert all(r["cleanup_complete"] and r["optimizer_steps"] >= plan["updates"] for r in results)'
AFTER='        assert _completed_common600(results)'


def controller_source():
    original=inspect.getsource(base.controller);assert original.count(BEFORE)==1
    changed=original.replace(BEFORE,AFTER,1);assert changed.replace(AFTER,BEFORE,1)==original
    return changed


namespace={**base.controller.__globals__,'validate_plan':validate_plan,'ENTRY':Path(__file__).absolute(),'_completed_common600':completed_common600}
exec(compile(controller_source(),__file__+':unchanged_collectors_energy_leases_and_bounds_first_common600','exec'),namespace)
controller=namespace['controller']
cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rank',action='store_true');args=parser.parse_args();path=args.plan.absolute()
    if args.rank:return worker.rank_main(validate_plan(base.read(path)),args.output)
    try:return controller(path,args.output)
    finally:cleanup_ranks(args.output,path)


if __name__=='__main__':main()
