import copy

import pytest

from inference_adk_qat_mtp_metrics import native_counter_evidence


def samples():
    return [dict(metrics={f'vllm:spec_decode_{name}_total{{model_name="target",engine="{rank}"}}': value+change
        for rank in range(6) for name, value in [('num_drafts', 10), ('num_draft_tokens', 20), ('num_accepted_tokens', 0)]})
        for change in (0, 2, 5)]


def test_each_target_rank_exercises_native_speculation_without_mfu_credit():
    evidence = native_counter_evidence(samples())
    assert evidence['all_six_ranks_exercised']
    assert all(row['counters']['num_drafts']['delta'] == 5 for row in evidence['per_rank'])
    assert not any('flops' in key.lower() for key in evidence)


def test_zero_accepted_drafts_still_proves_native_speculation_executed():
    values = samples()
    for sample in values:
        for key in sample['metrics']:
            if 'num_accepted_tokens' in key:
                sample['metrics'][key] = 0
    assert native_counter_evidence(values)['per_rank'][0]['counters']['num_accepted_tokens']['delta'] == 0


@pytest.mark.parametrize('change', ['missing_rank', 'reset', 'stalled', 'ambiguous', 'nonfinite'])
def test_missing_or_invalid_native_execution_evidence_fails(change):
    values = copy.deepcopy(samples())
    key = 'vllm:spec_decode_num_drafts_total{model_name="target",engine="0"}'
    if change == 'missing_rank':
        for sample in values:
            sample['metrics'] = {k:v for k,v in sample['metrics'].items() if 'engine="5"' not in k}
    elif change == 'reset': values[-1]['metrics'][key] = 0
    elif change == 'stalled':
        for sample in values: sample['metrics'][key] = 10
    elif change == 'ambiguous': values[0]['metrics'][key.replace('target', 'other_target')] = 10
    else: values[-1]['metrics'][key] = float('nan')
    with pytest.raises(ValueError):
        native_counter_evidence(values)
