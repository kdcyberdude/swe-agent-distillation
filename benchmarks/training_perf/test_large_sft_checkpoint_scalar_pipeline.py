import pytest

from benchmarks.training_perf import large_sft_checkpoint_scalar_pipeline as candidate
from benchmarks.training_perf.test_large_sft_token_pipeline_loss_readout import losses_fixture


def test_actual_worker_only_changes_scalar_materialization_and_reports_verified_state():
    source=candidate.source()
    assert source.replace("report['checkpoint_layer_scalars']=materialize(",'materialize(',1)==candidate.original.source()
    assert candidate.rank_main.__globals__['materialize'] is candidate.canonical.materialize
    assert candidate.main.__globals__['rank_main'] is candidate.rank_main
    assert candidate.main.__globals__['validate_plan'] is candidate.validate_plan


def test_new_entrypoint_requires_fresh_canonical_operation_admission(monkeypatch):
    monkeypatch.setattr(candidate.original,'validate_plan',lambda plan:'original checkpoint/norm preflight')
    monkeypatch.setattr(candidate.original.base,'sha',lambda path:'admission hash')
    evidence=dict(admitted=True,all6_canonical_decoder_jobs_closed=True,
        checkpoint_layer_scalar_sha256='actual scales',source_sha256={'corrected.py':'tested source'})
    monkeypatch.setattr(candidate.original.base,'read',lambda path:evidence)
    plan=dict(canonical_checkpoint_layer_scalars=True,
        canonical_decoder_admission=dict(path='admission',sha256='admission hash'),
        expected_checkpoint_layer_scalar_sha256='actual scales',source_sha256={'corrected.py':'tested source'})
    assert candidate.validate_plan(plan)=='original checkpoint/norm preflight'
    with pytest.raises(AssertionError):candidate.validate_plan({**plan,'canonical_decoder_admission':None})
    with pytest.raises(AssertionError):candidate.validate_plan({**plan,'expected_checkpoint_layer_scalar_sha256':'ones'})
    evidence['all6_canonical_decoder_jobs_closed']=False
    with pytest.raises(AssertionError):candidate.validate_plan(plan)


def test_pilot_audit_rejects_a_single_rank_with_wrong_checkpoint_scales():
    plan,results=losses_fixture();plan['expected_checkpoint_layer_scalar_sha256']='actual scales'
    for rank in results:
        rank['checkpoint_layer_scalars']=dict(layers=60,all_checkpoint_scalar_bytes=True,sha256='actual scales')
    assert candidate.validate_results(plan,results)['canonical_checkpoint_scale_rank_proofs']==6
    results[3]['checkpoint_layer_scalars']['sha256']='unit scales'
    with pytest.raises(AssertionError):candidate.validate_results(plan,results)
