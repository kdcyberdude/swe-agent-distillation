import pytest

from benchmarks.training_perf import large_sft_fresh_weight_v4_model as model
from benchmarks.training_perf import large_sft_fresh_weight_v4_model_readout as reader


def test_actual_decoder_methods_native_VJP_and_original_owner_lifetimes():
    assert model.Cache.decode.__code__ is model.resident.Cache.decode.__code__
    assert model.Cache.decode.__globals__['decoder'] is model.decoder
    assert model.initialize.__code__ is model.resident.Cache.__init__.__code__
    assert model.initialize.__globals__['decoder'] is model.decoder
    assert model.Cache.matmul is model.parent.Cache.matmul
    original=model.resident.core_binding.__wrapped__;bound=model.native_binding.__wrapped__
    assert bound.__code__ is original.__code__
    assert bound.__globals__['Cache'] is model.Cache and bound.__globals__['decoder'] is model.decoder
    assert model.source().replace(model.AFTER,model.BEFORE,1)==model.parent.parent.source()
    assert model.worker.__globals__['_make_execution'] is model.parent.make_execution
    assert model.worker.__globals__['_record_stage_profile'] is model.parent.record_profile


def test_decoder_identity_and_actual_cost_gate_are_required(monkeypatch):
    tested=dict(path=str(model.decoder.__file__),sha256=model.base.sha(model.decoder.__file__))
    proof=dict(tested_decoder_source=tested,complete=True,passed=True,native_CUDA_repack_and_BF16_word_semantics_passed=True,
        all_decode_cost_gates_passed=True,maximum_decode_to_current_cost_ratio=.95,costs=[dict(passed=True,ratio=.9)]*4,job={'job':True})
    job=dict(source_sha256={tested['path']:tested['sha256']})
    monkeypatch.setattr(model.parent.parent,'reference',lambda ref:job if ref==proof['job'] else proof)
    assert model.check_operation({}) is proof
    proof['costs'][-1]=dict(passed=False,ratio=.96)
    with pytest.raises(AssertionError):model.check_operation({})
    proof['costs'][-1]=dict(passed=True,ratio=.9);proof['tested_decoder_source']={**tested,'path':model.resident.decoder.__file__}
    with pytest.raises(AssertionError):model.check_operation({})


def test_closed_reader_resolves_real_relay_and_historical_sources():
    assert reader.validate_results.__code__ is reader.parent.validate_results.__code__
    runtime=reader.validate_results.__globals__['model']
    assert runtime.parent.wire.POLICY==reader.parent.reader_model.parent.wire.POLICY
    assert runtime.validate_plan.__globals__['_current_validate'].__globals__['_archived_sources'] is reader.parent.archived_sources
    assert reader.read_model.__globals__['validate_results'] is reader.validate_results
    assert reader.read_closed.__globals__['read_model'] is reader.read_model
