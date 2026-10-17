import pytest
from benchmarks.training_perf import large_sft_mfu25_readout as candidate
from benchmarks.training_perf.test_large_sft_milestone_readout import report,UUIDS


@pytest.mark.parametrize('mfu,expected',[(24.999,False),(25.,False),(25.001,True),(29.,True)])
def test_25percent_is_strict_and_keeps_each_minute(mfu,expected):
    value=report();value['sustained_MFU']['whole']['full_six_hardware']['MFU_lower_pct']=mfu
    passed,error=candidate.measured25(value,UUIDS)
    assert passed is expected and error is None
    assert len(value['sustained_MFU']['windows'])==10


@pytest.mark.parametrize('mutate',[
    lambda r:r['counters'][3]['windows'][10].update(full_window_counter_coverage=False),
    lambda r:r['energy600']['per_GPU'][5].update(boundary_brackets_complete=False),
    lambda r:r['sustained_MFU'].update(reserved_GPUs=[0,1,2,3,4]),
    lambda r:r['sustained_MFU']['windows'].pop(),
])
def test_30percent_cannot_hide_missing_counters_energy_hardware_or_minutes(mutate):
    value=report();value['sustained_MFU']['whole']['full_six_hardware']['MFU_lower_pct']=30.
    mutate(value);passed,error=candidate.measured25(value,UUIDS)
    assert not passed and error
