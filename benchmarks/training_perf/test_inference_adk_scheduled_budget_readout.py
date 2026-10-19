from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference_adk_scheduled_budget_readout import scheduled_tokens
from test_inference_adk_qat_spec_scheduler import observed, request, rows, schedule, update


@pytest.mark.parametrize('mode', ['chunks', 'rejected', 'stop', 'cancelled', 'stale', 'optimistic'])
def test_actual_native_hook_conserves_every_admitted_token(observed, mode):
    module, config, _ = observed
    scheduler = module.SpecObservedScheduler(config)
    scheduler.requests['r'] = request(limit=2 if mode == 'stop' else 100)
    expected = []

    def admit(count, tokens, drafts=0):
        output = schedule(scheduler, count, drafts)
        expected.append(count)
        update(scheduler, output, tokens)

    if mode == 'chunks':
        admit(3, []); admit(7, [11])
    else:
        admit(10, [11])
        if mode == 'optimistic':
            first, second = schedule(scheduler, 5, 4), schedule(scheduler, 5, 4)
            expected.extend([5, 5]); update(scheduler, first, [12]); update(scheduler, second, [13, 14])
        elif mode in ('cancelled', 'stale'):
            output = schedule(scheduler, 5, 4); expected.append(5)
            if mode == 'cancelled': del scheduler.requests['r']
            else: scheduler.requests['r'].num_stale_output_tokens = 1
            update(scheduler, output, [12])
        else:
            admit(5, [12, 13, 14] if mode == 'stop' else [12], 4)
    records = rows(module)
    assert [scheduled_tokens(r, 8192) for r in records] == expected
    assert sum(r['queries'] + r['non_useful_scheduled_queries'] for r in records) == sum(expected)


@pytest.mark.parametrize('change', ['negative', 'fractional', 'boolean', 'over_cap', 'bad_prefill', 'missing'])
def test_malformed_or_over_budget_counter_is_rejected(change):
    row = dict(queries=7000, non_useful_scheduled_queries=1192, uncached_prefill_tokens=6500)
    if change == 'negative': row['non_useful_scheduled_queries'] = -1
    elif change == 'fractional': row['queries'] = 7.5
    elif change == 'boolean': row['queries'] = True
    elif change == 'over_cap': row['non_useful_scheduled_queries'] += 1
    elif change == 'bad_prefill': row['uncached_prefill_tokens'] = 7001
    else: del row['non_useful_scheduled_queries']
    with pytest.raises((ValueError, KeyError)):
        scheduled_tokens(row, 8192)
