import inspect
import pytest
from benchmarks.training_perf import large_sft_fresh_async_sustained_run as runner


def test_controller_preserves_all_original_counter_energy_and_resource_operations():
    changed=runner.controller_source()
    assert changed.replace(runner.AFTER,runner.BEFORE,1)==inspect.getsource(runner.base.controller)
    for name in ('EnergyTrace','process_rss','subprocess','time','signal'):
        assert runner.controller.__globals__[name] is runner.base.controller.__globals__[name]
    assert runner.controller.__globals__['validate_plan'] is runner.validate_plan
    assert runner.controller.__globals__['_completed_common600'] is runner.completed_common600
    assert runner.COST['controller_seconds']==1280


def test_admission_preserves_every_math_field_and_requires_real_observer_and_exact_cost(monkeypatch):
    previous=dict(mode='pilot',minimum_seconds=0,updates=2,cost={'worker_seconds':720},operation={'targets':2027})
    control=dict(passed=True,actual_packet_completion_GPU_execution_verified=True,
        native_operation_coverage=dict(exact_natural_native_operation_coverage=True),measured_loop_MFU_percent=50.1)
    audit=dict(parameters=220,adapter_elements=43827200,seed7_all_six_actual_model_initial_adapters_match=True,seed11_CPU_repeated_bytes_exact=True)
    review=dict(job_label='new',seed=7,admit_one_bounded_sustained_run=True,worker_seconds=1220,controller_seconds=1280,queue_seconds=1310,
        trainer_host_GiB=164,queue_host_GiB=176,all_original_diagnostics_retained=True,actual_observer_control='control')
    refs={'previous':previous,'control':control,'audit':audit,'review':review};checked=[]
    monkeypatch.setattr(runner,'reference',lambda ref:refs[ref])
    monkeypatch.setattr(runner,'validate_pilot',lambda plan:checked.append(plan) or dict(_checkpoint_identity_verified=True))
    plan={**previous,'job_label':'new','mode':'sustained','minimum_seconds':600,'updates':20,'cost':dict(runner.COST),'seed':7,
        'stopping_policy':'first_all6_common600_after_warmup_max20_updates','sustained_control_plan':'previous',
        'sustained_control_readout':'control','matched_initial_adapter_CPU_audit':'audit','sustained_cost_review':'review'}
    assert runner.validate_plan(plan)['_checkpoint_identity_verified']
    assert checked[-1]['mode']=='pilot' and checked[-1]['updates']==2 and 'seed' not in checked[-1]
    for key,value in [('operation',{'targets':2028}),('updates',21),('cost',{**runner.COST,'controller_seconds':1281})]:
        with pytest.raises(AssertionError):runner.validate_plan({**plan,key:value})
    control['actual_packet_completion_GPU_execution_verified']=False
    with pytest.raises(AssertionError):runner.validate_plan(plan)
