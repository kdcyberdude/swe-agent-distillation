"""One-draft metadata/configuration and real inherited committed-work controls."""
import importlib.util
import json
from pathlib import Path

import pytest

from test_inference_adk_qat_mtp_scheduler import mtp, observed, storage, active_rows
from test_inference_adk_qat_spec_scheduler import request, schedule, update


@pytest.fixture
def one(mtp, storage, monkeypatch):
    _, legacy, config, ledger = mtp
    config.speculative_config.num_speculative_tokens = 1
    path = Path(__file__).with_name('inference_adk_qat_mtp1_scheduler.py')
    spec = importlib.util.spec_from_file_location('fixture_mtp1_scheduler', path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'MmapJSONL', lambda path: storage.MmapJSONL(path, capacity=16384))
    return module, legacy, config, ledger


@pytest.mark.parametrize('accepted', [0, 1])
def test_only_committed_one_draft_work_is_credited(one, accepted):
    module, legacy, config, ledger = one
    scheduler = module.Mtp1ObservedScheduler(config)
    scheduler.requests['r'] = request(cached=4, limit=accepted+2)
    update(scheduler, schedule(scheduler, 3), [])
    update(scheduler, schedule(scheduler, 3), [11])
    update(scheduler, schedule(scheduler, 2, drafts=1), list(range(accepted+1)))
    from inference_adk_flops import request_flops
    rows = active_rows(legacy)
    assert sum(r['useful_matrix_flops'] for r in rows) == request_flops(ledger, 10, 4, accepted+2)['total']
    assert sum(r['sampled_tokens'] for r in rows) == accepted+2
    assert sum(r['uncached_prefill_tokens'] for r in rows) == 6
    assert rows[-1]['non_useful_scheduled_queries'] == 1-accepted
    assert not any(r['invalid_requests'] for r in rows)
    assert len(scheduler.forwarded) == 3 and not scheduler._spec_cursors
    with next(legacy.WORK.glob('*.jsonl')).open() as stream:
        assert json.loads(next(stream))['speculation'] == 'mtp1'
    scheduler._spec_log.close()


@pytest.mark.parametrize('stop', ['optimistic_pipeline', 'EOS_tail'])
def test_async_and_EOS_one_draft_positions(one, stop):
    module, legacy, config, ledger = one
    scheduler = module.Mtp1ObservedScheduler(config)
    scheduler.requests['r'] = request(limit=3 if stop == 'optimistic_pipeline' else 100,
        eos=13 if stop == 'EOS_tail' else -1)
    update(scheduler, schedule(scheduler, 10), [11])
    if stop == 'optimistic_pipeline':
        first, second = schedule(scheduler, 2, 1), schedule(scheduler, 2, 1)
        update(scheduler, first, [12]);update(scheduler, second, [13])
    else:
        update(scheduler, schedule(scheduler, 2, 1), [12, 13])
    from inference_adk_flops import request_flops
    rows = active_rows(legacy)
    assert sum(r['useful_matrix_flops'] for r in rows) == request_flops(ledger, 10, 0, 3)['total']
    assert sum(r['sampled_tokens'] for r in rows) == 3
    assert rows[-1]['completed_requests'][0]['final_cursor'] == 12
    assert not any(r['invalid_requests'] for r in rows)
    if stop == 'optimistic_pipeline':
        assert sum(r['optimistic_position_adjustments'] for r in rows) == 1
    scheduler._spec_log.close()


@pytest.mark.parametrize('change', ['two', 'four', 'V1', 'ngram', 'synthetic', 'quantized', 'FP16', 'async', 'fast_KV'])
def test_one_draft_guard_rejects_other_modes(one, change):
    module, _, config, _ = one
    if change == 'two': config.speculative_config.num_speculative_tokens = 2
    elif change == 'four': config.speculative_config.num_speculative_tokens = 4
    elif change == 'V1': config.use_v2_model_runner = False
    elif change == 'ngram': config.speculative_config.method = 'ngram_gpu'
    elif change == 'synthetic': config.speculative_config.rejection_sample_method = 'synthetic'
    elif change == 'quantized': config.speculative_config.draft_model_config.quantization = 'fp8'
    elif change == 'FP16': config.model_config.dtype = 'torch.float16'
    elif change == 'async': config.scheduler_config.async_scheduling = False
    else: config.cache_config.kv_sharing_fast_prefill = True
    with pytest.raises(ValueError):module.Mtp1ObservedScheduler(config)


def test_original_two_draft_guard_remains_strict(mtp):
    module, _, config, _ = mtp
    config.speculative_config.num_speculative_tokens = 1
    with pytest.raises(ValueError):module.MtpObservedScheduler(config)
