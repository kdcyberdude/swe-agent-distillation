from benchmarks.training_perf import large_sft_fresh_cache33_long_worker as model


def test_long_execution_changes_cache_selectors_and_preserves_variable_update_close():
    assert model.execute.__code__ is model.foundation.execute.__code__
    assert model.execute.__globals__=={**model.foundation.execute.__globals__,'GPU_MLP':model.pilot.GPU_MLP}
    training=model.execute.__globals__['training']
    assert training.Overlap.close is model.foundation.stopping.close_native
    assert model.execute_native.__globals__['execute'] is model.execute
    assert model.make_native.__globals__['execute_native'] is model.execute_native
    assert model.make_native.__code__ is model.pilot.make_native.__code__
    assert model.native_execution.__globals__['native_execution'] is model.make_native
    assert model.make_execution.__globals__['native_execution'] is model.native_execution
    assert model.make_execution.__code__ is model.pilot.make_execution.__code__


def test_all_seeded_worker_stopping_initialization_and_diagnostics_remain_bound():
    assert model.worker.__code__ is model.foundation.worker.__code__
    assert model.worker.__globals__=={**model.foundation.worker.__globals__,'_make_execution':model.make_execution,
        '_resident':model.pilot.worker.__globals__['_resident'],'schedule':model.pilot.schedule,'__doc__':model.__doc__}
    assert model.worker.__globals__['schedule'].GPU_MLP==model.pilot.GPU_MLP
    assert model.owned_rank.__globals__['_worker'] is model.worker
    assert model.bound_rank.__globals__['owned_rank'] is model.owned_rank
    assert model.bound_outer.__globals__['bound_rank'] is model.bound_rank
    assert model.rank_main.__globals__['bound_outer'] is model.bound_outer
