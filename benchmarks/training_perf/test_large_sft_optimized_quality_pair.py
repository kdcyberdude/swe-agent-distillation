from copy import deepcopy

import pytest

from benchmarks.training_perf import large_sft_optimized_quality_pair as pair


def arm():
    return dict(job='job',plan=dict(source_sha256={},checkpoint_identity='checkpoint',inputs='inputs',
        quality_fixture='fixture',updates=5,operation=dict(minimum_training_seconds=0,optimizer_steps=5)),
        report=dict(ranks=[dict(original_adapter_sha256='same') for _ in range(6)],
            steps=[dict(update=i,useful_FLOPs=100,per_rank_gradient_norms=[2.]*6,global_loss=1.,
                nonzero_LoRA_A_gradient_counts=[0 if i==1 else 10]*6) for i in range(1,6)],
            continuous_measured_trajectory={},job_start_to_training_endpoint={}),
        score=dict(nll=1.,per_repo={'repo':dict(target_tokens=10,nll_sum=10.)}))


def test_five_updates_allow_only_measurement_stop_difference():
    control = arm()
    candidate = deepcopy(control)
    candidate['plan']['operation']['minimum_training_seconds'] = 600
    assert pair.compare(control,candidate)['bounded_five_update_quality_passed']
    candidate['plan']['operation']['optimizer_steps'] = 4
    with pytest.raises(ValueError,match='objective'):
        pair.compare(control,candidate)


@pytest.mark.parametrize('mutate',[
    lambda a:a['report']['steps'].pop(),
    lambda a:a['report']['ranks'][2].update(original_adapter_sha256='different'),
    lambda a:a['plan'].update(inputs='different masks'),
])
def test_incomplete_or_unmatched_state_is_rejected(mutate):
    control,candidate = arm(),arm()
    mutate(candidate)
    with pytest.raises(ValueError):
        pair.compare(control,candidate)


@pytest.mark.parametrize('mutate',[
    lambda a:a['report']['steps'][4].update(global_loss=1.021),
    lambda a:a['report']['steps'][4].update(per_rank_gradient_norms=[2.102]*6),
    lambda a:a['report']['steps'][2].update(nonzero_LoRA_A_gradient_counts=[0]*6),
    lambda a:a['score']['per_repo']['repo'].update(nll_sum=10.11),
])
def test_original_training_and_heldout_gates_remain_strict(mutate):
    control,candidate = arm(),arm()
    mutate(candidate)
    assert not pair.compare(control,candidate)['bounded_five_update_quality_passed']
