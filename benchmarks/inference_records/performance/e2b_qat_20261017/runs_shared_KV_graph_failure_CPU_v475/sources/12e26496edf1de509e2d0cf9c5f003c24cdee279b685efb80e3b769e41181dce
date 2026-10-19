from copy import deepcopy

import pytest

from inference_adk_qat_shared_graph_readout import admit


def evidence():
    graphs = dict(prepared=True, candidate_active=False, candidate_python_calls=2,
        alternate_graphs=1, extra_Torch_reserved_bytes=32 * 2**20)
    result = dict(attention_policy=dict(shared_graphs=graphs))
    profile = dict(restored=True, native_graphs_restored=True, frames=[dict(
        has_prefill=False, num_reqs=24, scheduled_tokens=120, scheduled_per_request=[5]*24,
        q5_candidate_graph_replayed=True, target_full_graph=True)])
    replies = [dict(index=i, output_token_ids=[i]*128, finish_reason='length',
        cached_tokens=31424, prompt_tokens=31485, original_prompt_matches=True) for i in range(24)]
    phases = [dict(name=name, responses=deepcopy(replies)) for name in
        ('native_prime', 'native_before', 'observed', 'native_after')]
    return result, profile, phases


def test_actual_graph_and_all_exact_control_arrays_admitted():
    assert admit(*evidence())['uniform_candidate_graph_frames'] == 1


@pytest.mark.parametrize('change', ['missing_replay', 'cached_tokens', 'tokens',
    'native_not_restored', 'candidate_active', 'extra_memory'])
def test_reject_incomplete_graph_or_changed_control_evidence(change):
    result, profile, phases = evidence()
    if change == 'missing_replay':
        profile['frames'][0]['q5_candidate_graph_replayed'] = False
    elif change == 'cached_tokens':
        phases[2]['responses'][0]['cached_tokens'] -= 16
    elif change == 'tokens':
        phases[2]['responses'][0]['output_token_ids'][12] += 1
    elif change == 'native_not_restored':
        profile['native_graphs_restored'] = False
    elif change == 'candidate_active':
        result['attention_policy']['shared_graphs']['candidate_active'] = True
    else:
        result['attention_policy']['shared_graphs']['extra_Torch_reserved_bytes'] = 512 * 2**20 + 1
    with pytest.raises(AssertionError):
        admit(result, profile, phases)
