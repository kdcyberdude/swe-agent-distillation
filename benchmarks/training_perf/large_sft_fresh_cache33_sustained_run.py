"""Common600 with exact33-cache storage and two separate collector CPU cores.

Keep original PM20 collectors, graphics-owner guard, counters, stopping and all
caps. Only this job's26-CPU partition changes; no workstation/service settings.
"""
from pathlib import Path
from types import FunctionType
try:
    from . import large_sft_fresh_async_sustained_run as parent
    from . import large_sft_fresh_cache33_long_worker as worker
except ImportError:
    import large_sft_fresh_async_sustained_run as parent
    import large_sft_fresh_cache33_long_worker as worker
base=parent.base;reference=worker.pilot.reference;measurement=parent.measurement
COST=parent.COST;METADATA=parent.METADATA|{'collector_CPU_isolation'};CHANGED=parent.CHANGED|{'collector_CPU_isolation'}
QUEUE_CPUs=list(range(26));TRAINER_CPUs=list(range(22))+[24,25];COLLECTOR_CPUs=[22,23]


def topology():
    root=Path('/sys/devices/system/cpu')
    return {str(cpu):{name:(root/f'cpu{cpu}/topology'/name).read_text().strip()
        for name in ('physical_package_id','core_id','thread_siblings_list')} for cpu in QUEUE_CPUs}


def partition(cores,proof,actual=None):
    assert cores==proof['queue_CPUs']==QUEUE_CPUs
    assert proof['trainer_CPUs']==TRAINER_CPUs and proof['collector_CPUs']==COLLECTOR_CPUs
    observed=topology() if actual is None else actual;assert observed==proof['topology'],'CPU topology changed'
    def physical(cpu):return observed[str(cpu)]['physical_package_id'],observed[str(cpu)]['core_id']
    trainer={physical(cpu) for cpu in TRAINER_CPUs};collectors={physical(cpu) for cpu in COLLECTOR_CPUs}
    assert len(trainer)==22 and len(collectors)==2 and not trainer&collectors
    assert sorted(TRAINER_CPUs+COLLECTOR_CPUs)==QUEUE_CPUs
    return TRAINER_CPUs,COLLECTOR_CPUs


validate_core=FunctionType(parent.validate_plan.__code__,{**parent.validate_plan.__globals__,
    'validate_pilot':worker.pilot.validate_plan,'reference':reference,'METADATA':METADATA,'CHANGED':CHANGED},'validate_plan')


def validate_plan(plan):
    checked=validate_core(plan);partition(QUEUE_CPUs,reference(plan['collector_CPU_isolation']))
    return checked


SEAMS=(
    ('    trainer_cores, collector_cores = cores[:24], cores[24:]',
     "    trainer_cores, collector_cores = partition(cores, reference(plan['collector_CPU_isolation']))"),
    ('            controller_pid=parent, pid=trainer.pid, job_start_ns=job_start_ns))',
     "            controller_pid=parent, pid=trainer.pid, job_start_ns=job_start_ns,\n"
     "            trainer_CPUs=trainer_cores, collector_CPUs=collector_cores, CPU_isolation_proof=plan['collector_CPU_isolation']))"))


def controller_source():
    original=parent.controller_source();changed=original
    for before,after in SEAMS:assert changed.count(before)==1;changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original,'Only child CPU partition and its launch receipt change'
    return changed


namespace={**parent.controller.__globals__,'validate_plan':validate_plan,'ENTRY':Path(__file__).absolute(),
    'partition':partition,'reference':reference}
exec(compile(controller_source(),__file__+':same_collectors_on_separate_physical_CPU_cores','exec'),namespace)
controller=namespace['controller']
cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'worker':worker,'validate_plan':validate_plan,
    'controller':controller,'cleanup_ranks':cleanup_ranks,'__doc__':__doc__},'main')


if __name__=='__main__':main()
