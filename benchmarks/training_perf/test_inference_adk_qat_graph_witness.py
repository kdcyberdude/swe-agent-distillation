import copy
import pytest

from inference_adk_qat_graph_witness import compare_phases, GRAPH_SIZES, MIXED_CASES, CHECKPOINT_SHA, CONFIG_SHA
from test_inference_adk_qat_prefill_model_witness import replies


def phases():
    rows = replies()
    rows[-1]['cached_tokens'] = 12096
    rows += [dict(case=name, cap=cap, temperature=temp, top_p=p, seed=42,
        prompt_tokens=12137, cached_tokens=12096, output_token_ids=[5], finish_reason='length')
        for name, cap, temp, p in MIXED_CASES]
    control = dict(executor_backend='uni', max_num_seqs=128, checkpoint_sha256=CHECKPOINT_SHA,
        config_sha256=CONFIG_SHA, native_runner='V2', async_scheduling=True,
        graph_mode='FULL_AND_PIECEWISE', graph_sizes=GRAPH_SIZES,
        policy=dict(installed=True), GPU_UUID='GPU-original', requests_sha256='input', responses=rows,
        dispatch=dict(installed=True, records=[dict(mode='PIECEWISE', uniform_decode=False, num_tokens=51, calls=1)]))
    candidate = copy.deepcopy(control)
    candidate['graph_mode'] = 'FULL'
    candidate['dispatch']['records'][0]['mode'] = 'FULL'
    return control, candidate


def test_all_matched_actual_cases_pass_and_changed_outputs_fail():
    control, candidate = phases()
    assert compare_phases(control, candidate)['passed']
    for index in (4, 7):
        changed = copy.deepcopy(candidate)
        changed['responses'][index]['output_token_ids'] = [6]
        assert not compare_phases(control, changed)['passed']


@pytest.mark.parametrize('change', ['unused_mode', 'decode_only', 'capture_sizes', 'wrong_mode',
    'checkpoint', 'input', 'device', 'cache', 'empty', 'suffix_length', 'max_seqs', 'cold_cache'])
def test_an_unused_mode_or_mismatched_execution_contract_is_rejected(change):
    control, candidate = phases()
    if change == 'unused_mode': candidate['dispatch']['records'][0]['mode'] = 'NONE'
    elif change == 'decode_only': candidate['dispatch']['records'][0]['uniform_decode'] = True
    elif change == 'capture_sizes': candidate['graph_sizes'] = [128]
    elif change == 'wrong_mode': candidate['graph_mode'] = 'FULL_AND_PIECEWISE'
    elif change == 'checkpoint': candidate['checkpoint_sha256'] = 'other'
    elif change == 'input': candidate['requests_sha256'] = 'other'
    elif change == 'device': candidate['GPU_UUID'] = 'GPU-other'
    elif change == 'cache': candidate['responses'][-1]['cached_tokens'] = 0
    elif change == 'empty': candidate['responses'][-1]['output_token_ids'] = []
    elif change == 'suffix_length': candidate['responses'][-1]['prompt_tokens'] -= 1
    elif change == 'max_seqs': candidate['max_num_seqs'] = 12
    else:
        for row in candidate['responses'][:4]: row['cached_tokens'] = 12096
    with pytest.raises(ValueError):
        compare_phases(control, candidate)
