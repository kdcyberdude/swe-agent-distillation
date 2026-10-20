from benchmarks.training_perf import large_sft_fresh_decode_expand_long_worker as model


def test_original_seeded_common600_updates_and_every_diagnostic_are_unchanged():
    assert model.worker.__code__ is model.foundation.worker.__code__
    expected={**model.foundation.worker.__globals__,'_make_execution':model.make_execution,
        '_resident':model.worker.__globals__['_resident'],'__doc__':model.__doc__}
    assert model.worker.__globals__==expected
    assert model.worker.__globals__['_resident'].binding is model.pilot.weights
    assert model.make_execution.__code__ is model.pilot.make_execution.__code__
    assert model.make_execution.__globals__['lookahead_binding'] is model.pilot.lookahead_binding
    assert model.make_execution.__globals__['native_execution'] is model.native_execution
    assert model.native_execution.__globals__['native_execution'] is model.make_native
    assert model.make_native.__globals__['execute_native'] is model.foundation.native_execution
    assert model.foundation.execute.__globals__['training'].Overlap.close is model.foundation.stopping.close_native


def test_actual_rank_chain_uses_expanded_weights_without_short_update_stopping():
    assert model.owned_rank.__globals__['_worker'] is model.worker
    assert model.bound_rank.__globals__['owned_rank'] is model.owned_rank
    assert model.bound_outer.__globals__['bound_rank'] is model.bound_rank
    assert model.rank_main.__globals__['bound_outer'] is model.bound_outer
    assert model.worker.__globals__['_completed_update'] is model.foundation.progress.completed_update
    assert model.worker.__globals__['_verify_initial'] is model.foundation.initial
    assert model.worker.__globals__['_finish_diagnostics'] is model.foundation.finish
