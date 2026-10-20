import pytest
from benchmarks.training_perf import large_sft_fresh_cache33_rank_cpu_model as model,large_sft_fresh_cache33_rank_cpu_readout as reader


def test_fixed_rank_cores_are_distinct_L3_local_and_exclude_CPU_analysis_sibling():
    proof=dict(rank_CPUs=model.RANK_CPUs,topology=model.topology());model.validate_topology(proof)
    changed={**proof,'rank_CPUs':[[7,8,9],*proof['rank_CPUs'][1:]]}
    with pytest.raises(AssertionError):model.validate_topology(changed)


def test_actual_math_worker_changes_only_the_readonly_profile_callback():
    assert model.worker.__code__ is model.parent.worker.__code__
    assert model.worker.__globals__=={**model.parent.worker.__globals__,'_record_stage_profile':model.profile}
    assert model.owned_rank.__globals__['_worker'] is model.worker
    assert model.bound_rank.__globals__['owned_rank'] is model.owned_rank
    assert model.bound_outer.__globals__['bound_rank'] is model.bound_rank
    assert model.native_rank.__globals__['bound_outer'] is model.bound_outer


def test_reader_retains_every_original_gradient_endpoint_storage_and_observer_check():
    assert reader.read_storage.__code__ is reader.parent.closed.__code__
    assert reader.read_reuse.__code__ is reader.parent.read_reuse.__code__
    assert reader.validate_results.__code__ is reader.parent.validate_results.__code__
    assert reader.read_completion.__globals__['read_async'] is reader.read_async
    assert reader.reader_model.GPU_MLP==reader.parent.model.GPU_MLP
