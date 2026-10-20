import copy

import pytest
from inference_adk_qat_mtp_query3_witness import CASES, compare, request_groups


def phases():
    response = dict(case='fixture', cap=512, temperature=0., top_p=1., seed=42, ignore_eos=True,
        prompt_tokens=8, output_token_ids=[1, 2], generated_tokens=2, finish_reason='length', cached_tokens=0)
    return [dict(responses=[copy.deepcopy(response)]) for _ in range(3)]


def test_original_controls_and_concurrent_diagnostic_are_separate():
    groups = request_groups()
    assert [case[:4] for group in groups[:2] for case in group] == list(CASES)
    assert all(not case[4] for group in groups[:2] for case in group)
    assert len(groups[2]) == 120 and len({case[0] for case in groups[2]}) == 120
    assert all(case[1:] == (512, 0., 1., True) for case in groups[2])


def test_cache_hit_equality_is_descriptive():
    rows = phases()
    rows[1]['responses'][0]['cached_tokens'] = 8
    result = compare(rows)
    assert result['passed'] and not result['cases'][0]['cached_tokens_equal']


@pytest.mark.parametrize('field,value', [
    ('output_token_ids', [1, 3]), ('finish_reason', 'stop'), ('ignore_eos', False)])
def test_candidate_output_stop_and_parameter_changes_fail(field, value):
    rows = phases()
    rows[1]['responses'][0][field] = value
    result = compare(rows)
    assert result['native_repeat_passed'] and not result['candidate_passed'] and not result['passed']
    assert result['failure_category'] == 'candidate_output_or_stop_difference'


def test_native_repeat_instability_is_identified():
    rows = phases()
    rows[2]['responses'][0]['output_token_ids'] = [1, 3]
    result = compare(rows)
    assert result['candidate_passed'] and not result['native_repeat_passed'] and not result['passed']
    assert result['failure_category'] == 'native_repeat_unstable'
