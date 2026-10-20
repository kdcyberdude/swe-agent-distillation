import copy
import json

import pytest

from inference_adk_flops import request_flops
from inference_adk_qat_spec_witness import reconcile


@pytest.fixture
def evidence(tmp_path):
    ledger = dict(projections_per_query=10, head_per_sample=20,
                  attention=[dict(flops_per_pair=4, window=3), dict(flops_per_pair=8, window=None)],
                  gdn_matrix_per_query=0, gdn_conv_channels=0, gdn_conv_kernel=0)
    responses, completed = [], []
    for rid, cached, generated in [('cold', 0, 128), ('cached', 8, 2)]:
        canonical = request_flops(ledger, 10, cached, generated)
        responses.append(dict(request_id=rid, prompt_tokens=10, cached_tokens=cached, generated_tokens=generated))
        completed.append(dict(request_id=rid, prompt_tokens=10, cached_tokens=cached,
            generated_tokens=generated, computed_prompt_tokens=10-cached,
            queries=canonical['queries'], final_cursor=10+generated-1, useful_matrix_flops=canonical['total']))
    step = dict(type='step', queries=sum(row['queries'] for row in completed),
                sampled_tokens=130, uncached_prefill_tokens=12,
                useful_matrix_flops=sum(row['useful_matrix_flops'] for row in completed),
                invalid_requests=[], completed_requests=completed,
                optimistic_position_adjustments=17, non_useful_scheduled_queries=101)
    rows = [dict(type='metadata', rank=0), step]
    return tmp_path, ledger, responses, rows


def test_native_response_cache_and_tokens_reconcile_independently(evidence):
    directory, ledger, responses, rows = evidence
    (directory / 'rank0.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    audit = reconcile(directory, responses, ledger)
    assert audit['completed_requests'] == 2 and audit['generated_tokens'] == 130
    assert audit['computed_prompt_tokens'] == 12
    assert audit['optimistic_position_adjustments'] == 17
    assert audit['original_cache_and_emitted_tokens_independently_reconciled']


@pytest.mark.parametrize('suffix', ['abcdef12', 'zzzzzzzz', 'abc123'])
def test_native_randomized_ids_are_mapped_without_losing_identity(evidence, suffix):
    directory, ledger, responses, rows = evidence
    for row in rows[1]['completed_requests']:
        row['request_id'] += '-' + suffix
    (directory / 'rank0.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    if suffix == 'abcdef12':
        audit = reconcile(directory, responses, ledger)
        assert audit['internal_request_ids'] == dict(cold='cold-abcdef12', cached='cached-abcdef12')
    else:
        with pytest.raises(ValueError, match='request ID format'):
            reconcile(directory, responses, ledger)


def test_two_internal_ids_cannot_claim_one_client_response(evidence):
    directory, ledger, responses, rows = evidence
    rows[1]['completed_requests'][0]['request_id'] = 'cold-abcdef12'
    rows[1]['completed_requests'][1]['request_id'] = 'cold-12345678'
    (directory / 'rank0.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    with pytest.raises(ValueError, match='map uniquely'):
        reconcile(directory, responses, ledger)


@pytest.mark.parametrize('change', ['emitted', 'cached', 'tail_flops', 'step_total', 'invalid', 'missing'])
def test_raw_or_incomplete_counts_cannot_pass(evidence, change):
    directory, ledger, responses, rows = evidence
    responses, rows = copy.deepcopy(responses), copy.deepcopy(rows)
    if change == 'emitted':
        responses[0]['generated_tokens'] += 1
    elif change == 'cached':
        responses[1]['cached_tokens'] -= 1
    elif change == 'tail_flops':
        rows[1]['completed_requests'][0]['useful_matrix_flops'] += 10
    elif change == 'step_total':
        rows[1]['sampled_tokens'] += 1
    elif change == 'invalid':
        rows[1]['invalid_requests'] = ['cold']
    else:
        rows[1]['completed_requests'].pop()
    (directory / 'rank0.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    with pytest.raises(ValueError):
        reconcile(directory, responses, ledger)
