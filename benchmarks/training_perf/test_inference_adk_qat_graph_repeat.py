import copy
import pytest

from inference_adk_qat_graph_repeat import compare_repeat
from test_inference_adk_qat_mixed_full_witness import phases


def test_native_variation_is_reported_without_turning_collection_into_equality():
    original, _ = phases()
    original['dispatch']['native_full_replays'] = 16
    repeated = copy.deepcopy(original)
    assert compare_repeat(original, repeated)['native_repeat_exact']
    repeated['responses'][0]['output_token_ids'] = [6]
    result = compare_repeat(original, repeated)
    assert not result['native_repeat_exact']
    assert result['emitted_ID_and_stop_equality'] == [False]+[True]*8


@pytest.mark.parametrize('change', ['mode', 'input', 'mixed_graph', 'missing_case', 'not_one_query'])
def test_changed_repeat_contract_is_rejected(change):
    original, _ = phases()
    original['dispatch']['native_full_replays'] = 16
    repeated = copy.deepcopy(original)
    if change == 'mode': repeated['graph_mode'] = 'FULL'
    elif change == 'input': repeated['requests_sha256'] = 'changed'
    elif change == 'mixed_graph': repeated['dispatch']['mixed_full_policy']['enabled'] = True
    elif change == 'missing_case': repeated['responses'].pop()
    else: repeated['responses'][-1]['cached_tokens'] -= 1
    with pytest.raises(ValueError):
        compare_repeat(original, repeated)
