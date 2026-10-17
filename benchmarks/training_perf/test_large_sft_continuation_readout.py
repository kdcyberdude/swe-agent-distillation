import copy

import pytest

from benchmarks.training_perf import large_sft_continuation_readout as module


def arm():
    initial = dict(initial_adapter_sha256='a',input_ids_sha256='b',fixture_sha256='c',loss_start=32000,
        target_tokens=200,global_target_tokens=2027,loss_world_size_scale=6,CPU_RNG_sha256='cpu',CUDA_RNG_sha256='cuda')
    summary = dict(restored_optimizer_sha256='adam',row=dict(global_loss_contribution=.5,adapter_grad_norm=10.))
    return dict(job='/job',plan=dict(source_sha256={'source':'hash'},diagnostic_restart={'checkpoint':'hash'},
        diagnostic_seed=7,inputs='/fixture',quality_fixture={'path':'heldout'},operation={'kind':'original'}),
        ranks=[dict(initial=copy.deepcopy(initial),summary=copy.deepcopy(summary)) for _ in range(6)],
        score=dict(nll=2.,per_repo={f'repo{i}':dict(target_tokens=100,nll_sum=200.) for i in range(23)}), evidence_sha256={})


def test_identical_continuation_passes_bounded_endpoint_only():
    report = module.compare(arm(),arm())
    assert report['bounded_continuation_passed'] and report['heldout']['delta_nats_per_target'] == 0
    assert report['original_three_update_gate_failure_unchanged']
    assert not report['numerical_qualified'] and not report['broader_training_quality_qualified']


@pytest.mark.parametrize('mismatch',['rng','optimizer','sources','input'])
def test_actual_state_mismatches_fail_closed(mismatch):
    candidate = arm()
    if mismatch == 'rng': candidate['ranks'][3]['initial']['CUDA_RNG_sha256'] = 'other'
    elif mismatch == 'optimizer': candidate['ranks'][0]['summary']['restored_optimizer_sha256'] = 'other'
    elif mismatch == 'input': candidate['ranks'][5]['initial']['input_ids_sha256'] = 'other'
    else: candidate['plan']['source_sha256'] = {'source':'other'}
    with pytest.raises(ValueError): module.compare(arm(),candidate)


def test_original_norm_and_quality_limits_are_not_relaxed():
    candidate = arm()
    for rank in candidate['ranks']: rank['summary']['row']['adapter_grad_norm'] = 10.51
    report = module.compare(arm(),candidate)
    assert report['heldout']['passed'] and not report['bounded_continuation_passed']
    candidate = arm()
    for repo in candidate['score']['per_repo'].values(): repo['nll_sum'] = 201.1
    report = module.compare(arm(),candidate)
    assert report['training_screen_passed'] and not report['bounded_continuation_passed']
