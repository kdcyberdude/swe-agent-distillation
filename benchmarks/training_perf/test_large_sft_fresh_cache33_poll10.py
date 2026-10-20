import pytest
from benchmarks.training_perf import large_sft_fresh_cache33_poll10_model as model,large_sft_fresh_cache33_poll10_readout as reader


def test_execution_and_update_keep_original_code_with_only_observer_factory_rebound():
    assert model.native_execution.__code__ is model.parent.native_execution.__code__
    assert model.native_execution.__globals__=={**model.parent.native_execution.__globals__,'completion':model.completion}
    assert model.completion.Binding is model.polling.Binding
    assert model.make_execution.__code__ is model.parent.make_execution.__code__
    assert model.worker.__code__ is model.parent.worker.__code__
    assert model.worker.__globals__=={**model.parent.worker.__globals__,'_make_execution':model.make_execution}


def test_original_credit_reproduction_and_monotonic_conservative_sensitivity_are_required():
    proof=dict(complete=True,passed=True,new_GPU_work=False,original_interval_and_all10windows_reproduced_exactly=True,
        all_delayed_bounds_monotonically_reduce_or_preserve_credited_work=True,profile_overhead_causal_gain_proven=False,
        sensitivity=[dict(additional_observation_delay_seconds=delay,minute_MFU_percent=[49.]*10) for delay in (0.,.001,.005,.010,.020)])
    model.validate_poll_evidence(proof)
    for key in ('passed','original_interval_and_all10windows_reproduced_exactly','all_delayed_bounds_monotonically_reduce_or_preserve_credited_work'):
        with pytest.raises(AssertionError):model.validate_poll_evidence({**proof,key:False})


def test_reader_retains_full_original_tensor_and_work_checks():
    assert reader.read_storage.__code__ is reader.parent.closed.__code__
    assert reader.read_reuse.__code__ is reader.parent.read_reuse.__code__
    assert reader.validate_results.__code__ is reader.parent.validate_results.__code__
    assert reader.read_completion.__globals__['read_async'] is reader.read_async
