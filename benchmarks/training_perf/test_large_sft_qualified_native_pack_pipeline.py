import pytest

from benchmarks.training_perf import large_sft_qualified_native_pack_pipeline as candidate


def test_real_worker_only_overrides_the_previously_admitted_stage_and_keeps_quality_protocol():
    assert candidate.rank_main.__code__ is candidate.parent.rank_main.__code__
    before=candidate.parent.rank_main.__globals__;after=candidate.rank_main.__globals__
    assert before.keys()==after.keys()
    assert [key for key in before if before[key] is not after[key]]==['layers']
    assert after['layers'] is candidate.packed._layers
    assert candidate.main.__globals__['rank_main'] is candidate.rank_main
    assert candidate.main.__globals__['validate_plan'] is candidate.validate_plan


def test_requires_closed_canonical_decoders_and_prospective_baseline_without_rewriting_old_gates(monkeypatch):
    monkeypatch.setattr(candidate.parent,'validate_plan',lambda plan:plan)
    monkeypatch.setattr(candidate.base,'sha',lambda path:'pin')
    decoder=dict(admitted=True,all2_canonical_native_pack_decoder_jobs_closed=True,
        checkpoint_layer_scalar_sha256='actual',source_sha256={'admitted.py':'hash'})
    baseline=dict(passed=True,canonical_checkpoint_scale_rank_proofs=6,
        all3_actual_updates_finite_and_identical_across_ranks=True,
        schema='large_sft_prospective_quality_protocol_pipeline_pilot_readout_v1',records=dict(job='original job'))
    monkeypatch.setattr(candidate.base,'read',lambda path:decoder if path=='decoder' else baseline)
    plan=dict(global_native_probability_parts_forward=True,native_pack_decoder_admission=dict(path='decoder',sha256='pin'),
        prospective_pipeline_pilot_acceptance=dict(path='baseline',sha256='pin'),expected_checkpoint_layer_scalar_sha256='actual',
        source_sha256={'admitted.py':'hash'},baseline_pipeline_job='original job')
    assert candidate.validate_plan(plan) is plan
    baseline['all3_actual_updates_finite_and_identical_across_ranks']=False
    with pytest.raises(AssertionError):candidate.validate_plan(plan)
    baseline['all3_actual_updates_finite_and_identical_across_ranks']=True
    decoder['all2_canonical_native_pack_decoder_jobs_closed']=False
    with pytest.raises(AssertionError):candidate.validate_plan(plan)
