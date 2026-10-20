import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest


@pytest.fixture
def observed(tmp_path, monkeypatch):
    class Native:
        def __init__(self, config):
            self.requests = {}
            self.forwarded = []

        def _update_after_schedule(self, output):
            for rid, count in output.num_scheduled_tokens.items():
                self.requests[rid].num_computed_tokens += count
            return 'native-schedule'

        def update_from_output(self, output, model):
            self.forwarded.append((output, model))
            result = NS(outputs=[])
            for rid in output.num_scheduled_tokens:
                request = self.requests.get(rid)
                if request is None or request.is_finished() or request.num_stale_output_tokens:
                    continue
                raw = model.sampled_token_ids[model.req_id_to_index[rid]]
                drafts = len(output.scheduled_spec_decode_tokens.get(rid, []))
                if drafts and raw:
                    request.num_computed_tokens -= drafts - (len(raw) - 1)
                keep = 0
                for token in raw:
                    keep += 1
                    request.generated.append(token)
                    if token == request.eos or len(request.generated) == request.limit:
                        request.status = NS(name='FINISHED_STOPPED')
                        break
                del raw[keep:]
                if raw:
                    result.outputs.append(NS(request_id=rid, new_token_ids=raw,
                        finish_reason='stop' if request.is_finished() else None))
                if request.is_finished():
                    del self.requests[rid]
            self.last_result = {0: result}
            return self.last_result

    monkeypatch.setitem(sys.modules, 'vllm.v1.core.sched.async_scheduler', NS(AsyncScheduler=Native))
    path = Path(__file__).with_name('inference_adk_qat_spec_scheduler.py')
    spec = importlib.util.spec_from_file_location('fixture_spec_observer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'WORK', tmp_path / 'ledger')
    monkeypatch.setattr(module, 'validate_native', lambda: None)
    monkeypatch.setattr(module, 'CONFIG_SHA', hashlib.sha256(b'{}').hexdigest())
    ledger = dict(model_type='gemma4_text', projections_per_query=10, head_per_sample=20,
                  attention=[dict(flops_per_pair=4, window=3), dict(flops_per_pair=6, window=3),
                             dict(flops_per_pair=8, window=None)],
                  gdn_matrix_per_query=0, gdn_conv_channels=0, gdn_conv_kernel=0)
    monkeypatch.setattr(module, 'coefficients', lambda _: ledger)
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    (checkpoint / 'config.json').write_text('{}')
    config = NS(parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_index=0),
                speculative_config=NS(method='ngram_gpu', num_speculative_tokens=4),
                cache_config=NS(kv_sharing_fast_prefill=False), use_v2_model_runner=False,
                scheduler_config=NS(async_scheduling=True), kv_transfer_config=None, ec_transfer_config=None,
                model_config=NS(max_model_len=32768, model=str(checkpoint)))
    return module, config, ledger


def request(cached=0, prompt=10, limit=100, eos=-1):
    row = NS(num_computed_tokens=cached, num_prompt_tokens=prompt, num_preemptions=0,
             num_stale_output_tokens=0, use_structured_output=False, resumable=False,
             pooling_params=None, status=NS(name='RUNNING'), generated=[], limit=limit, eos=eos)
    row.is_finished = lambda: row.status.name.startswith('FINISHED')
    return row


def schedule(scheduler, count, drafts=0):
    output = NS(num_scheduled_tokens={'r': count}, scheduled_spec_decode_tokens={'r': [7] * drafts})
    assert scheduler._update_after_schedule(output) == 'native-schedule'
    return output


def update(scheduler, output, tokens):
    model = NS(req_id_to_index={'r': 0}, sampled_token_ids=[list(tokens)])
    result = scheduler.update_from_output(output, model)
    assert result is scheduler.last_result
    assert scheduler.forwarded[-1] == (output, model)
    return result


def rows(module):
    return [json.loads(line) for line in next(module.WORK.glob('*.jsonl')).read_text().splitlines()][1:]


@pytest.mark.parametrize('drafts,accepted', [(1,0),(1,1),(4,0),(4,2),(4,4)])
def test_cache_chunks_and_acceptance_match_canonical_useful_work(observed, drafts, accepted):
    module, config, ledger = observed
    config.speculative_config.num_speculative_tokens = drafts
    scheduler = module.SpecObservedScheduler(config)
    assert len(scheduler._spec_attention) == 2
    scheduler.requests['r'] = request(cached=4, limit=accepted + 2)
    update(scheduler, schedule(scheduler, 3), [])
    update(scheduler, schedule(scheduler, 3), [11])
    update(scheduler, schedule(scheduler, drafts+1, drafts=drafts), list(range(accepted + 1)))
    from inference_adk_flops import request_flops
    expected = request_flops(ledger, 10, 4, accepted + 2)
    records = rows(module)
    assert sum(r['useful_matrix_flops'] for r in records) == expected['total']
    assert sum(r['queries'] for r in records) == expected['queries']
    assert sum(r['sampled_tokens'] for r in records) == accepted + 2
    assert sum(r['uncached_prefill_tokens'] for r in records) == 6
    assert records[-1]['non_useful_scheduled_queries'] == drafts - accepted
    assert records[-1]['completed_requests'][0]['final_cursor'] == 10 + accepted + 1
    assert not scheduler._spec_cursors
    assert len(scheduler.forwarded) == 3
    assert not any(r['invalid_requests'] for r in records)


@pytest.mark.parametrize('drafts,first_tokens,limit', [(1,[12],3),(4,[12,13,14],5)])
def test_two_optimistic_inflight_steps_use_committed_positions(observed,drafts,first_tokens,limit):
    module, config, ledger = observed
    config.speculative_config.num_speculative_tokens=drafts
    scheduler = module.SpecObservedScheduler(config)
    original = request(limit=limit)
    scheduler.requests['r'] = original
    update(scheduler, schedule(scheduler, 10), [11])
    first, second = schedule(scheduler, drafts+1, drafts), schedule(scheduler, drafts+1, drafts)
    assert original.num_computed_tokens == 10+2*(drafts+1)
    update(scheduler, first, first_tokens)
    assert original.num_computed_tokens == 10+2*(drafts+1)-(drafts-len(first_tokens)+1)
    update(scheduler, second, [15])
    assert original.num_computed_tokens == 10+limit-1
    from inference_adk_flops import request_flops
    records = rows(module)
    assert sum(r['useful_matrix_flops'] for r in records) == request_flops(ledger, 10, 0, limit)['total']
    assert records[-1]['completed_requests'][0]['final_cursor'] == 10+limit-1
    assert sum(r['optimistic_position_adjustments'] for r in records) == 1
    assert not any(r['invalid_requests'] for r in records)


@pytest.mark.parametrize('drafts',[0,2,3,5])
def test_other_draft_counts_require_separate_qualification(observed,drafts):
    module,config,_=observed
    config.speculative_config.num_speculative_tokens=drafts
    with pytest.raises(ValueError,match='Spec ledger requires'):
        module.SpecObservedScheduler(config)


def test_out_of_order_callbacks_invalidate_accounting(observed):
    module, config, _ = observed
    scheduler = module.SpecObservedScheduler(config)
    scheduler.requests['r'] = request()
    first, second = schedule(scheduler, 3), schedule(scheduler, 3)
    update(scheduler, second, [])
    update(scheduler, first, [])
    records = rows(module)
    assert all(r['invalid_requests'] == ['r'] and not r['queries'] for r in records)


def test_following_inflight_step_after_length_finish_is_discarded(observed):
    module, config, _ = observed
    scheduler = module.SpecObservedScheduler(config)
    scheduler.requests['r'] = request(limit=2)
    update(scheduler, schedule(scheduler, 10), [11])
    first, second = schedule(scheduler, 5, 4), schedule(scheduler, 5, 4)
    update(scheduler, first, [12, 13, 14, 15, 16])
    update(scheduler, second, [17])
    records = rows(module)
    assert records[-1]['queries'] == records[-1]['sampled_tokens'] == 0
    assert records[-1]['non_useful_scheduled_queries'] == 5
    assert sum(r['sampled_tokens'] for r in records) == 2
    assert not scheduler._spec_cursors


@pytest.mark.parametrize('limit,eos,raw,generated', [
    (4, -1, [12, 13, 14, 15, 16], 4),
    (100, 99, [12, 99, 14, 15, 16], 3),
])
def test_post_stop_or_length_tokens_do_not_credit_unused_verification(observed, limit, eos, raw, generated):
    module, config, ledger = observed
    scheduler = module.SpecObservedScheduler(config)
    original = request(limit=limit, eos=eos)
    scheduler.requests['r'] = original
    update(scheduler, schedule(scheduler, 10), [11])
    update(scheduler, schedule(scheduler, 5, 4), raw)
    records = rows(module)
    from inference_adk_flops import request_flops
    assert sum(r['sampled_tokens'] for r in records) == len(original.generated) == generated
    assert sum(r['useful_matrix_flops'] for r in records) == request_flops(ledger, 10, 0, generated)['total']
    assert records[-1]['non_useful_scheduled_queries'] == 6 - generated


def test_cancelled_inflight_step_is_excluded_and_cursor_released(observed):
    module, config, _ = observed
    scheduler = module.SpecObservedScheduler(config)
    scheduler.requests['r'] = request()
    output = schedule(scheduler, 10)
    del scheduler.requests['r']
    update(scheduler, output, [11])
    row = rows(module)[-1]
    assert row['queries'] == row['sampled_tokens'] == row['useful_matrix_flops'] == 0
    assert row['non_useful_scheduled_queries'] == 10 and not row['invalid_requests']
    assert not scheduler._spec_cursors


@pytest.mark.parametrize('change', ['preempted', 'stale', 'id_reused'])
def test_invalid_generation_cannot_credit_work(observed, change):
    module, config, _ = observed
    scheduler = module.SpecObservedScheduler(config)
    original = request()
    scheduler.requests['r'] = original
    output = schedule(scheduler, 10)
    if change == 'preempted':
        original.num_preemptions = 1
    elif change == 'stale':
        original.num_stale_output_tokens = 10
    else:
        scheduler.requests['r'] = request()
    update(scheduler, output, [11])
    row = rows(module)[-1]
    assert row['queries'] == row['useful_matrix_flops'] == 0
    assert row['non_useful_scheduled_queries'] == 10
    assert row['invalid_requests'] == ([] if change == 'id_reused' else ['r'])


@pytest.mark.parametrize('args', [(0, 10, 0, 10, 0), (0, 10, 0, 3, 1),
                                  (10, 10, 10, 5, 0), (32767, 10, 32767, 5, 5),
                                  (4, 10, 5, 3, 0)])
def test_rejects_unreconciled_boundaries(observed, args):
    module, _, _ = observed
    with pytest.raises(ValueError):
        module.committed_queries(*args)


@pytest.mark.parametrize('field,value', [('use_v2_model_runner', True), ('speculative_config', None),
                                       ('kv_transfer_config', object()), ('ec_transfer_config', object())])
def test_requires_explicit_native_supported_contract(observed, field, value):
    module, config, _ = observed
    setattr(config, field, value)
    with pytest.raises(ValueError, match='Spec ledger requires'):
        module.SpecObservedScheduler(config)


def test_original_observer_still_rejects_speculation(observed):
    _, config, _ = observed
    path = Path(__file__).with_name('inference_adk_qat_scheduler.py')
    spec = importlib.util.spec_from_file_location('fixture_original_observer', path)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    with pytest.raises(ValueError, match='no speculation'):
        original.ObservedScheduler(config)
