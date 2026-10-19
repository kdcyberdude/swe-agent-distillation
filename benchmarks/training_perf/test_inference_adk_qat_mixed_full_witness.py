import copy
import pytest

from inference_adk_qat_graph_witness import GRAPH_SIZES
from inference_adk_qat_mixed_full_witness import compare_phases
from test_inference_adk_qat_graph_witness import phases as original_phases


def phases():
    control, candidate = original_phases()
    candidate['graph_mode'] = 'FULL_AND_PIECEWISE'
    for value in (control, candidate):
        value['responses'].append(dict(case='cached_one_query17', cap=17, temperature=0., top_p=1., seed=42,
            prompt_tokens=12129, cached_tokens=12128, output_token_ids=[5], finish_reason='length'))
        value['dispatch']['records'].append(dict(mode='FULL' if value is candidate else 'PIECEWISE',
            uniform_decode=False, num_tokens=1, input_max_query_len=1, calls=1))
        value['dispatch']['records'][0]['input_max_query_len'] = 41
    control['dispatch'].update(mixed_full_policy=dict(enabled=False),
        replay_records=[dict(uniform_token_count=1, padded_tokens=1, max_query_len=None, calls=16)])
    candidate['dispatch'].update(mixed_full_policy=dict(enabled=True, uniform_graphs_preserved=True,
        original_piecewise_captures_preserved=True, original_piecewise_graphs=35,
        query_length_paths_preserved=True, original_uniform_graphs=19, added_mixed_graphs=53,
        single_query_mixed_graphs=19, multi_query_mixed_graphs=34, capture_token_counts=GRAPH_SIZES),
        replay_records=[dict(uniform_token_count=1, padded_tokens=1, max_query_len=None, calls=16),
                        dict(uniform_token_count=None, padded_tokens=48, max_query_len=48, calls=1),
                        dict(uniform_token_count=None, padded_tokens=1, max_query_len=1, calls=1)])
    return control, candidate


def test_matched_outputs_and_actual_general_and_uniform_replays_are_required():
    control, candidate = phases()
    assert compare_phases(control, candidate)['passed']
    changed = copy.deepcopy(candidate)
    changed['responses'][0]['output_token_ids'] = [6]
    assert not compare_phases(control, changed)['passed']


@pytest.mark.parametrize('change', ['no_general', 'no_single_prefill', 'no_uniform', 'uniform_changed',
    'policy_not_enabled', 'wrong_capture_count', 'wrong_attention_path', 'no_one_query_case', 'two_uncached_queries',
    'piecewise_removed', 'wrong_piecewise_count'])
def test_missing_physical_replay_or_decode_preservation_is_rejected(change):
    control, candidate = phases()
    if change == 'no_general': candidate['dispatch']['replay_records'].pop(1)
    elif change == 'no_single_prefill': candidate['dispatch']['replay_records'].pop()
    elif change == 'no_uniform': candidate['dispatch']['replay_records'].pop(0)
    elif change == 'uniform_changed': candidate['dispatch']['mixed_full_policy']['uniform_graphs_preserved'] = False
    elif change == 'policy_not_enabled': candidate['dispatch']['mixed_full_policy']['enabled'] = False
    elif change == 'wrong_capture_count': candidate['dispatch']['mixed_full_policy']['added_mixed_graphs'] -= 1
    elif change == 'wrong_attention_path': candidate['dispatch']['mixed_full_policy']['query_length_paths_preserved'] = False
    elif change == 'piecewise_removed': candidate['dispatch']['mixed_full_policy']['original_piecewise_captures_preserved'] = False
    elif change == 'wrong_piecewise_count': candidate['dispatch']['mixed_full_policy']['original_piecewise_graphs'] -= 1
    elif change == 'no_one_query_case': candidate['responses'].pop()
    else: candidate['responses'][-1]['cached_tokens'] -= 1
    with pytest.raises(ValueError):
        compare_phases(control, candidate)
