import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

from test_inference_adk_qat_mmap_scheduler import storage
from test_inference_adk_qat_spec_scheduler import observed, request, schedule, update


@pytest.fixture
def mtp(observed, storage, monkeypatch):
    legacy, config, ledger = observed
    monkeypatch.setitem(sys.modules, 'inference_adk_qat_spec_scheduler', legacy)
    monkeypatch.setitem(sys.modules, 'inference_adk_qat_mmap_scheduler', storage)
    path = Path(__file__).with_name('inference_adk_qat_mtp_scheduler.py')
    spec = importlib.util.spec_from_file_location('fixture_mtp_scheduler', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'MmapJSONL', lambda path: storage.MmapJSONL(path, capacity=16_384))
    config.use_v2_model_runner = True
    config.speculative_config = NS(method='mtp', num_speculative_tokens=2, rejection_sample_method='standard',
        draft_model_config=NS(quantization=None, dtype='torch.bfloat16'))
    config.model_config.quantization = 'compressed-tensors'
    config.model_config.dtype = 'torch.bfloat16'
    return module, legacy, config, ledger


def active_rows(legacy):
    return [value for line in next(legacy.WORK.glob('*.jsonl')).read_text().splitlines()
        for value in [json.loads(line)] if value['type'] == 'step' and value['end_ns'] > 0]


def test_native_engine_keyword_constructor_and_arguments_are_forwarded(mtp, monkeypatch):
    module, legacy, config, _ = mtp
    native_init = legacy.AsyncScheduler.__init__
    calls = []
    cache = object()
    def initialize(self, vllm_config, **kwargs):
        calls.append((vllm_config, kwargs))
        native_init(self, vllm_config)
    monkeypatch.setattr(legacy.AsyncScheduler, '__init__', initialize)
    scheduler = module.MtpObservedScheduler(vllm_config=config, kv_cache_config=cache, log_stats=True)
    assert calls == [(config, dict(kv_cache_config=cache, log_stats=True))]
    scheduler._spec_log.close()


@pytest.mark.parametrize('accepted', [0, 1, 2])
def test_mtp2_cache_chunks_and_acceptance_preserve_canonical_work(mtp, accepted):
    module, legacy, config, ledger = mtp
    with pytest.raises(ValueError):
        legacy.SpecObservedScheduler(config)
    scheduler = module.MtpObservedScheduler(config)
    path = next(legacy.WORK.glob('*.jsonl'))
    initial_size = path.stat().st_size
    scheduler.requests['r'] = request(cached=4, limit=accepted+2)
    update(scheduler, schedule(scheduler, 3), [])
    update(scheduler, schedule(scheduler, 3), [11])
    update(scheduler, schedule(scheduler, 3, drafts=2), list(range(accepted+1)))
    from inference_adk_flops import request_flops
    expected = request_flops(ledger, 10, 4, accepted+2)
    rows = active_rows(legacy)
    assert sum(row['useful_matrix_flops'] for row in rows) == expected['total']
    assert sum(row['sampled_tokens'] for row in rows) == accepted+2
    assert sum(row['uncached_prefill_tokens'] for row in rows) == 6
    assert rows[-1]['non_useful_scheduled_queries'] == 2-accepted
    assert rows[-1]['completed_requests'][0]['final_cursor'] == 10+accepted+1
    assert len(scheduler.forwarded) == 3 and not scheduler._spec_cursors
    assert not any(row['invalid_requests'] for row in rows)
    assert path.stat().st_size == initial_size
    with path.open() as stream:
        header = json.loads(next(stream))
    assert header['speculation'] == 'mtp2' and header['storage'] == 'preallocated_MAP_SHARED_JSONL'
    assert header['committed_position_source_sha256'] == hashlib.sha256(Path(legacy.__file__).read_bytes()).hexdigest()
    scheduler._spec_log.close()


@pytest.mark.parametrize('stop', ['optimistic_pipeline', 'EOS_tail'])
def test_mtp2_counts_committed_outputs_after_async_rejection_or_stop(mtp, stop):
    module, legacy, config, ledger = mtp
    scheduler = module.MtpObservedScheduler(config)
    scheduler.requests['r'] = request(limit=4 if stop == 'optimistic_pipeline' else 100,
        eos=13 if stop == 'EOS_tail' else -1)
    update(scheduler, schedule(scheduler, 10), [11])
    if stop == 'optimistic_pipeline':
        first, second = schedule(scheduler, 3, 2), schedule(scheduler, 3, 2)
        update(scheduler, first, [12, 13])
        update(scheduler, second, [14])
        generated = 4
    else:
        update(scheduler, schedule(scheduler, 3, 2), [12, 13, 14])
        generated = 3
    from inference_adk_flops import request_flops
    rows = active_rows(legacy)
    assert sum(row['useful_matrix_flops'] for row in rows) == request_flops(ledger, 10, 0, generated)['total']
    assert sum(row['sampled_tokens'] for row in rows) == generated
    assert not any(row['invalid_requests'] for row in rows)
    assert rows[-1]['completed_requests'][0]['final_cursor'] == 10+generated-1
    if stop == 'optimistic_pipeline':
        assert sum(row['optimistic_position_adjustments'] for row in rows) == 1
    else:
        assert rows[-1]['non_useful_scheduled_queries'] == 1
    scheduler._spec_log.close()


@pytest.mark.parametrize('change', ['V1', 'ngram', 'four_drafts', 'synthetic', 'draft_quantized', 'target_FP16'])
def test_original_or_nonstandard_configs_are_rejected(mtp, change):
    module, _, config, _ = mtp
    if change == 'V1': config.use_v2_model_runner = False
    elif change == 'ngram': config.speculative_config.method = 'ngram_gpu'
    elif change == 'four_drafts': config.speculative_config.num_speculative_tokens = 4
    elif change == 'synthetic': config.speculative_config.rejection_sample_method = 'synthetic'
    elif change == 'draft_quantized': config.speculative_config.draft_model_config.quantization = 'compressed-tensors'
    else: config.model_config.dtype = 'torch.float16'
    with pytest.raises(ValueError):
        module.MtpObservedScheduler(config)


@pytest.mark.parametrize('accepted', [0, 1, 2, 3, 4])
def test_mtp4_cache_chunks_reconcile_only_committed_target_work(mtp, accepted):
    module, legacy, config, ledger = mtp
    config.speculative_config.num_speculative_tokens = 4
    scheduler = module.Mtp4ObservedScheduler(vllm_config=config)
    scheduler.requests['r'] = request(cached=4, limit=accepted+2)
    update(scheduler, schedule(scheduler, 3), [])
    update(scheduler, schedule(scheduler, 3), [11])
    update(scheduler, schedule(scheduler, 5, drafts=4), list(range(accepted+1)))
    from inference_adk_flops import request_flops
    rows = active_rows(legacy)
    assert sum(row['useful_matrix_flops'] for row in rows) == request_flops(ledger, 10, 4, accepted+2)['total']
    assert sum(row['sampled_tokens'] for row in rows) == accepted+2
    assert sum(row['uncached_prefill_tokens'] for row in rows) == 6
    assert rows[-1]['non_useful_scheduled_queries'] == 4-accepted
    assert not any(row['invalid_requests'] for row in rows)
    assert len(scheduler.forwarded) == 3 and not scheduler._spec_cursors
    with next(legacy.WORK.glob('*.jsonl')).open() as stream:
        assert json.loads(next(stream))['speculation'] == 'mtp4'
    scheduler._spec_log.close()


@pytest.mark.parametrize('stop', ['optimistic_pipeline', 'EOS_tail'])
def test_mtp4_async_pipeline_and_EOS_do_not_credit_unused_drafts(mtp, stop):
    module, legacy, config, ledger = mtp
    config.speculative_config.num_speculative_tokens = 4
    scheduler = module.Mtp4ObservedScheduler(config)
    scheduler.requests['r'] = request(limit=7 if stop == 'optimistic_pipeline' else 100,
        eos=13 if stop == 'EOS_tail' else -1)
    update(scheduler, schedule(scheduler, 10), [11])
    if stop == 'optimistic_pipeline':
        first, second = schedule(scheduler, 5, 4), schedule(scheduler, 5, 4)
        update(scheduler, first, [12, 13, 14, 15, 16])
        update(scheduler, second, [17])
        generated = 7
    else:
        update(scheduler, schedule(scheduler, 5, 4), [12, 13, 14, 15, 16])
        generated = 3
    from inference_adk_flops import request_flops
    rows = active_rows(legacy)
    assert sum(row['useful_matrix_flops'] for row in rows) == request_flops(ledger, 10, 0, generated)['total']
    assert sum(row['sampled_tokens'] for row in rows) == generated
    assert not any(row['invalid_requests'] for row in rows)
    if stop == 'optimistic_pipeline':
        assert sum(row['optimistic_position_adjustments'] for row in rows) == 1
    else:
        assert rows[-1]['non_useful_scheduled_queries'] == 3
    scheduler._spec_log.close()


def test_mtp4_class_rejects_two_draft_runtime(mtp):
    module, _, config, _ = mtp
    with pytest.raises(ValueError):
        module.Mtp4ObservedScheduler(config)
