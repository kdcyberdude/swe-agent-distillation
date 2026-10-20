import pytest
from benchmarks.training_perf.restart_20261019_retained import large_sft50_chain_cache33_quality_seed7_v1 as chain


def proof():
    return dict(passed=True,actual_GPU_execution_source_and_all_update_diagnostics_verified=True,seed=7,updates=13,total_cache_sites=33,
        measurement=dict(common600=dict(start_ns=1,end_ns=600_000_000_001),all_ten_minute_windows_reported=True,
            same_window_counters_and_energy_complete=True,conservative_measured_MFU_above50=True,useful_work=dict(conservative_interval_above50=True)))


def test_only_exact_supported_longer_seed7_endpoint_is_admitted():
    assert chain.admit(proof())==13
    for field,value in (('seed',11),('updates',20),('total_cache_sites',31),('passed',False)):
        changed=proof();changed[field]=value
        with pytest.raises(AssertionError):chain.admit(changed)


def test_short_or_incomplete_or_below_target_measurement_cannot_spend_native_quality_budget():
    for key in ('all_ten_minute_windows_reported','same_window_counters_and_energy_complete','conservative_measured_MFU_above50'):
        changed=proof();changed['measurement'][key]=False
        with pytest.raises(AssertionError):chain.admit(changed)
    changed=proof();changed['measurement']['common600']['end_ns']-=1
    with pytest.raises(AssertionError):chain.admit(changed)
    changed=proof();changed['measurement']['useful_work']['conservative_interval_above50']=False
    with pytest.raises(AssertionError):chain.admit(changed)
