import copy

import pytest

from benchmarks.training_perf import large_sft_continuation_admission as module


def evidence():
    metric = dict(passed=True,significant_outlier_count=0,exact_zero_row_leakage_count=0)
    numerical = dict(schema='large_sft_same_state_numerical_admission_review_v1',
        all_targeted_operation_gates_passed=True,same_state_comparison=dict(passed=True,norm_relative_difference=.025),
        retained_historical_pilot=dict(original_trajectory_screen_passed=False,heldout_passed=True),
        admit_two_bounded_continuations=True,rationale='Reviewed same-state differences.',cases=[])
    for rank,layer in ((2,59),(3,10),(4,10),(5,7)):
        numerical['cases'].append(dict(rank=rank,layer=layer,passed=True,
            full_forward_bit_comparison=dict(passed=True,different_BF16_bit_patterns=0),
            comparisons={arm:{name:dict(metric) for name in ('Y','gQ','gK','gV')} for arm in ('native','candidate')}))
    comparison = dict(matched_identity_verified=True,genuine_updates=1,initial_Adam_counter=3,final_Adam_counter=4,
        original_three_update_gate_failure_unchanged=True,training_screen_passed=True,bounded_continuation_passed=True,
        heldout=dict(passed=True,policy=copy.deepcopy(module.continuation.quality.POLICY)))
    return numerical, comparison


def test_actual_numerical_and_fresh_quality_requirements():
    module.authorize(*evidence())


@pytest.mark.parametrize('failure',['forward','outlier','missing_case','state','norm','quality','threshold','historical'])
def test_failed_or_incomplete_evidence_cannot_admit_sustained(failure):
    numerical,comparison = evidence()
    if failure == 'forward': numerical['cases'][0]['full_forward_bit_comparison']['different_BF16_bit_patterns'] = 1
    elif failure == 'outlier': numerical['cases'][1]['comparisons']['candidate']['gK']['significant_outlier_count'] = 1
    elif failure == 'missing_case': numerical['cases'].pop()
    elif failure == 'state': comparison['matched_identity_verified'] = False
    elif failure == 'norm': numerical['same_state_comparison']['norm_relative_difference'] = .051
    elif failure == 'quality': comparison['heldout']['passed'] = False
    elif failure == 'threshold': comparison['heldout']['policy']['maximum_nll_delta_nats_per_target'] = .1
    else: numerical['retained_historical_pilot']['original_trajectory_screen_passed'] = True
    with pytest.raises(ValueError): module.authorize(numerical,comparison)
