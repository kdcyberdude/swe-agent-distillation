from copy import deepcopy
import pytest
from benchmarks.training_perf import large_sft_fresh_cache33_sustained_run as runner,large_sft_fresh_cache33_sustained_readout as reader


def test_CPU_partition_has_separate_physical_cores_and_rejects_topology_drift():
    topology={str(cpu):dict(physical_package_id='0',core_id=str(cpu%24),thread_siblings_list=f'{cpu%24},{cpu%24+24}') for cpu in range(26)}
    proof=dict(queue_CPUs=list(range(26)),trainer_CPUs=list(range(22))+[24,25],collector_CPUs=[22,23],topology=topology)
    assert runner.partition(list(range(26)),proof,topology)==(proof['trainer_CPUs'],proof['collector_CPUs'])
    bad=deepcopy(proof);bad['collector_CPUs']=[24,25]
    with pytest.raises(AssertionError):runner.partition(list(range(26)),bad,topology)
    changed=deepcopy(topology);changed['22']['core_id']='0'
    with pytest.raises(AssertionError):runner.partition(list(range(26)),proof,changed)
    with pytest.raises(AssertionError):runner.partition(list(range(1,27)),proof,topology)


def test_controller_keeps_stopping_collectors_owner_integrity_and_original_budgets():
    source=runner.controller_source();original=runner.parent.controller_source()
    for before,after in reversed(runner.SEAMS):source=source.replace(after,before,1)
    assert source==original
    assert runner.validate_core.__code__ is runner.parent.validate_plan.__code__
    assert runner.validate_core.__globals__['validate_pilot'] is runner.worker.pilot.validate_plan
    assert runner.COST==dict(worker_seconds=1220,controller_seconds=1280,host_max_ram_gib=164)
    assert runner.main.__globals__['worker'] is runner.worker and runner.main.__globals__['controller'] is runner.controller
    assert runner.controller.__globals__['partition'] is runner.partition


def test_every_original_long_update_and_counter_readout_remains_bound_to33_caches():
    assert reader.read_common600.__code__ is reader.parent.closed.__code__
    assert reader.read_common600.__globals__['runner'] is runner
    assert reader.read_common600.__globals__['read_async'] is reader.read_async
    assert reader.read_async.__globals__['read_model'] is reader.read_model
    assert reader.read_model.__globals__['validate_results'] is reader.validate_results
    assert reader.validate_results.__code__ is reader.parent.validate_results.__code__
    assert reader.validate_results.__globals__['model'].validate_plan is reader.closed_validate
    assert reader.legacy.GPU_MLP==reader.legacy.schedule.GPU_MLP==runner.worker.pilot.GPU_MLP
    assert reader.closed_core.__globals__['validate_pilot'] is reader.pilot_reader.closed_validate
