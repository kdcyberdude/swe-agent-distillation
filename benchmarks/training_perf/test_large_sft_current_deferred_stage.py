import pytest
import json
from pathlib import Path

from benchmarks.training_perf import large_sft_current_deferred_stage as candidate


def test_original_roots_gradient_word_and_quota_gates_remain_around_deferred_binding():
    source=candidate.source()
    assert 'with anchors.binding(debug=True) as binding:' in source and 'with _deferred.binding()' in source
    assert "torch.equal(x.view(torch.int16),y.view(torch.int16))" in source
    assert "previous['checkpoint_layer_scalars']['sha256']==report['checkpoint_layer_scalars']['sha256']" in source
    assert 'worker=_guarded_worker(torch,worker,plan)' in source
    assert '_root_checks(plan)' in source and "debug_hashes_preclude_performance_claim=True" in source
    assert "binding['current_deferred_MLP_failure']=deferred_binding" in source


def test_unreleased_groups_or_unwarmed_shapes_cannot_pass_stage_validation():
    proof=dict(restored=True,all_groups_and_flags_released=True,cache_visits=60,finished_cache_visits=60,
        native_warm_encodes=960,deferred_encodes=960,overflow_checks=30,warm_full_record_word_checks=7,
        warmed_record_values=list(range(7)),field_borrows=1920)
    attempts=[]
    for index in range(2):
        row=dict(native_warm_learning=index==0,record_encodes=32,record_decodes=32,all_groups_and_flags_released=True,
            overflow_checks=index,passed_before_first_decode=bool(index))
        attempts.append(dict(attempt=index,documents=[dict(execution=dict(layers=[dict(value_cache=dict(lossless_GPU_MLP=True,bounded_lossless_codec=dict(row))) for _ in range(5)])) for _ in range(6)]))
    report=dict(attempts=attempts);candidate.validate_deferred(proof,report)
    for change in (dict(all_groups_and_flags_released=False),dict(warm_full_record_word_checks=6),dict(overflow_checks=29)):
        with pytest.raises(AssertionError):candidate.validate_deferred({**proof,**change},report)
    attempts[1]['documents'][0]['execution']['layers'][0]['value_cache']['bounded_lossless_codec']['passed_before_first_decode']=False
    with pytest.raises(AssertionError):candidate.validate_deferred(proof,report)


def test_stage_cannot_reuse_word_proof_for_changed_codec_sources(monkeypatch,tmp_path):
    sources={str(Path(module.__file__).absolute()):'qualified' for module in
        (candidate.deferred.runtime,candidate.deferred.runtime.parent,candidate.deferred.runtime.native)}
    (tmp_path/'job.json').write_text(json.dumps(dict(source_sha256=sources)))
    proof=dict(passed=True,all6_32actual_and_all_bits_exact=True,all6_overflows_fail_closed=True,
        capacity_variants_bounded_to_N_only=True,model_admitted=False,receipt=dict(path=str(tmp_path/'receipt.json')))
    monkeypatch.setattr(candidate.parent,'validate_settings',lambda plan:plan)
    monkeypatch.setattr(candidate.parent.quota,'reference',lambda ref:proof)
    plan=dict(physical_gpu=3,selected_layer_indices=list(range(21,29)),native_full_GPU_MLP=[24,25,26,27,28],
        passes=2,runtime_capacity_operation={},source_sha256=dict(sources))
    assert candidate.validate_settings(plan) is plan
    plan['source_sha256'][next(iter(sources))]='changed'
    with pytest.raises(AssertionError,match='exact GPU-tested'):candidate.validate_settings(plan)
