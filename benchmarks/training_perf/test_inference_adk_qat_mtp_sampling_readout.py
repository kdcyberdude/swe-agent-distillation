from copy import deepcopy

import pytest

from inference_adk_qat_mtp_sampling_readout import frame_points, point_key


PROMPT = [0, 1, 2, 3, 4]


def fixture():
    params = dict(seeds=[901, 42], temperature=[0, .2], top_p=[1, .95], top_k=[3, 3], min_p=[0, 0])
    record = dict(index=0, num_reqs=1, req_ids=['a'], idx_mapping_cpu=[1],
                  cu_num_logits_cpu=[0, 1], sampling_CPU=deepcopy(params))
    tensors = {'sampling.' + k:v for k, v in params.items()}
    tensors.update({'input.idx_mapping':[1], 'input.cu_num_logits':[0, 1],
        'input.query_start_loc':[0, 2], 'input.positions':[3, 4], 'input.input_ids':[3, 4],
        'input.logits_indices':[1], 'input.expanded_idx_mapping':[1],
        'request.computed_tokens':[0, 3], 'num_sampled':[1], 'num_rejected':[0],
        'sampled_token_ids':[[10, -1]]})
    requests = {'a':dict(index=0, output_token_ids=[10, 11, 12])}
    return record, tensors, requests


def test_partial_prefill_uses_the_logit_position_and_ignores_inactive_seed_slots():
    record, tensors, requests = fixture()
    result = frame_points(record, tensors, requests, PROMPT, 3)
    assert result['all_active_params_expected'] and result['all_sampled_prefixes_match']
    assert result['points'][0]['prediction_index'] == 0
    assert result['points'][0]['represented_generated_prefix'] == []
    assert result['active_states'][0]['GPU']['seeds'] == 42


def test_different_admission_and_row_order_still_align_the_same_request_and_prefix():
    record, tensors, requests = fixture()
    old = frame_points(record, tensors, requests, PROMPT, 3)['points'][0]
    record.update(num_reqs=2, req_ids=['b', 'a'], idx_mapping_cpu=[0, 1], cu_num_logits_cpu=[0, 1, 2])
    requests['b'] = dict(index=1, output_token_ids=[10, 11])
    tensors.update({'input.idx_mapping':[0, 1], 'input.cu_num_logits':[0, 1, 2],
        'input.query_start_loc':[0, 1, 2], 'input.positions':[4, 4], 'input.input_ids':[4, 4],
        'input.logits_indices':[0, 1], 'input.expanded_idx_mapping':[0, 1],
        'num_sampled':[1, 1], 'num_rejected':[0, 0], 'sampled_token_ids':[[10], [10]]})
    new = frame_points(record, tensors, requests, PROMPT, 3)['points'][1]
    assert old['row'] != new['row'] and point_key(old) == point_key(new)


def test_different_unaccepted_draft_tokens_do_not_earn_same_input_comparison_credit():
    record, tensors, requests = fixture()
    record['cu_num_logits_cpu'] = [0, 2]
    tensors.update({'input.cu_num_logits':[0, 2], 'input.query_start_loc':[0, 2],
        'input.positions':[5, 6], 'input.input_ids':[10, 100], 'input.logits_indices':[0, 1],
        'input.expanded_idx_mapping':[1, 1], 'sampled_token_ids':[[11]], 'num_rejected':[1]})
    a = frame_points(record, tensors, requests, PROMPT, 3)['points']
    tensors['input.input_ids'][-1] = 200
    b = frame_points(record, tensors, requests, PROMPT, 3)['points']
    assert point_key(a[0]) == point_key(b[0])
    assert a[1]['absolute_position'] == b[1]['absolute_position'] and point_key(a[1]) != point_key(b[1])


def test_wrong_GPU_state_is_reported_instead_of_assumed_to_match_the_seed_fixture():
    record, tensors, requests = fixture()
    tensors['sampling.seeds'][1] = 17
    result = frame_points(record, tensors, requests, PROMPT, 3)
    assert not result['all_active_params_expected'] and not result['all_active_CPU_GPU_params_equal']


def test_inconsistent_logit_to_request_mapping_is_rejected():
    record, tensors, requests = fixture()
    tensors['input.expanded_idx_mapping'][0] = 0
    with pytest.raises(AssertionError):
        frame_points(record, tensors, requests, PROMPT, 3)
