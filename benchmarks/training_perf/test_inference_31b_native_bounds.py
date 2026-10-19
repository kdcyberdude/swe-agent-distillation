import pytest

from inference_31b_native_bounds import bounds
from inference_adk_flops import request_flops


LEDGER = dict(projections_per_query=100, head_per_sample=20, attention=[],
              gdn_conv_channels=0, gdn_matrix_per_query=0)


def start(time, prompt=10, cap=100):
    return dict(model_started_ns=int(time*1e9), prompt_tokens=prompt,
                parameters=dict(max_completion_tokens=cap))


def finish(time, n, cached=0):
    return dict(finished_ns=int(time*1e9), usage=dict(prompt_tokens=10, completion_tokens=n,
                prompt_tokens_details=dict(cached_tokens=cached)))


def test_complete_crossing_and_unfinished_calls_have_distinct_credit():
    starts = dict(whole=start(2), left=start(0), right=start(8), unfinished=start(9), outside=start(12))
    finishes = dict(whole=finish(4, 3), left=finish(3, 4), right=finish(12, 5))
    r = bounds(starts, finishes, LEDGER, 1, 11)
    work = lambda n: request_flops(LEDGER, 10, 0, n)['total']
    assert r['useful_FLOPs_lower'] == work(3)
    assert r['useful_FLOPs_upper'] == work(3)+work(4)+work(5)+work(100)
    assert r['completed_generated_tokens'] == 3 and r['completed_uncached_prompt_tokens'] == 10
    assert r['completed_calls'] == 1 and len(r['boundary_or_incomplete_calls']) == 3
    assert r['provider_interval_union_seconds'] == 6


def test_upper_work_respects_combined32K_and_does_not_credit_unknown_output():
    r = bounds(dict(a=start(1, 32700, 16384)), {}, LEDGER, 0, 2)
    assert r['useful_FLOPs_upper'] == request_flops(LEDGER, 32700, 0, 68)['total']
    assert r['useful_FLOPs_lower'] == r['completed_generated_tokens'] == 0


@pytest.mark.parametrize('fault', ['cache', 'prompt', 'cap', 'reverse'])
def test_invalid_provider_usage_is_rejected(fault):
    a, b = start(1), finish(2, 3)
    if fault == 'cache': b['usage']['prompt_tokens_details']['cached_tokens'] = 1
    if fault == 'prompt': b['usage']['prompt_tokens'] = 11
    if fault == 'cap': b['usage']['completion_tokens'] = 101
    if fault == 'reverse': b['finished_ns'] = 0
    with pytest.raises(ValueError): bounds(dict(a=a), dict(a=b), LEDGER, 0, 3)
