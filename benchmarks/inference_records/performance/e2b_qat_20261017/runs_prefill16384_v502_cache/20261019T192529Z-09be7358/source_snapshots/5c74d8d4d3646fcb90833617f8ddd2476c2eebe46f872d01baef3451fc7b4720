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
        def _update_after_schedule(self, output):
            for rid, count in output.num_scheduled_tokens.items():
                self.requests[rid].num_computed_tokens += count
            return 'native-schedule-result'
        def update_from_output(self, output, model_output):
            return model_output
    monkeypatch.setitem(sys.modules, 'vllm.v1.core.sched.async_scheduler', NS(AsyncScheduler=Native))
    path = Path(__file__).with_name('inference_adk_qat_scheduler.py')
    spec = importlib.util.spec_from_file_location('fixture_step_observer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'WORK', tmp_path)
    ledger = dict(model_type='gemma4_text', projections_per_query=10, head_per_sample=20,
                  attention=[dict(flops_per_pair=4, window=3), dict(flops_per_pair=6, window=3),
                             dict(flops_per_pair=8, window=None)])
    monkeypatch.setattr(module, 'coefficients', lambda _: ledger)
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    (checkpoint / 'config.json').write_text('{}')
    config = NS(parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_index=2),
                speculative_config=None, cache_config=NS(kv_sharing_fast_prefill=False),
                scheduler_config=NS(async_scheduling=True),
                model_config=NS(max_model_len=32768, model=str(checkpoint)))
    return module, config, ledger


def test_logical_chunked_prefill_cached_prefix_decode_and_native_forwarding(observed):
    module, config, ledger = observed
    scheduler = module.ObservedScheduler(config)
    assert len(scheduler._work_attention) == 2  # Fold equal windows, retaining the full reference ledger.
    scheduler.requests['r'] = NS(num_computed_tokens=4, num_prompt_tokens=10, num_preemptions=0)
    for count, sampled in ((3, []), (3, [5]), (1, [6])):
        output = NS(num_scheduled_tokens={'r': count}, padded_gpu_tokens=128)
        assert scheduler._update_after_schedule(output) == 'native-schedule-result'
        model_output = NS(req_id_to_index={'r': 0}, sampled_token_ids=[sampled])
        assert scheduler.update_from_output(scheduler_output=output, model_runner_output=model_output) is model_output
    rows = [json.loads(line) for line in next(module.WORK.glob('*.jsonl')).read_text().splitlines()]
    from benchmarks.training_perf.inference_adk_flops import request_flops
    full_ledger = ledger | dict(gdn_matrix_per_query=0, gdn_conv_channels=0, gdn_conv_kernel=0)
    expected = request_flops(full_ledger, 10, 4, 2)['total']
    assert sum(r['useful_matrix_flops'] for r in rows[1:]) == expected
    assert sum(r['queries'] for r in rows[1:]) == 7
    assert sum(r['uncached_prefill_tokens'] for r in rows[1:]) == 6
    assert all(r['start_ns'] <= r['end_ns'] and not r['invalid_requests'] for r in rows[1:])
    assert scheduler.requests['r'].num_computed_tokens == 11


def test_cancelled_inflight_queries_are_excluded(observed):
    module, config, _ = observed
    scheduler = module.ObservedScheduler(config)
    scheduler.requests['r'] = NS(num_computed_tokens=10, num_prompt_tokens=10, num_preemptions=0)
    output = NS(num_scheduled_tokens={'r': 1})
    scheduler._update_after_schedule(output)
    del scheduler.requests['r']
    scheduler.update_from_output(output, NS(req_id_to_index={}, sampled_token_ids=[]))
    row = json.loads(next(module.WORK.glob('*.jsonl')).read_text().splitlines()[-1])
    assert row['queries'] == row['useful_matrix_flops'] == 0
    assert row['discarded_queries'] == 1


def test_prefill_without_any_sampled_output_still_counts_only_real_queries(observed):
    module, config, _ = observed
    scheduler = module.ObservedScheduler(config)
    scheduler.requests['r'] = NS(num_computed_tokens=0, num_prompt_tokens=10, num_preemptions=0)
    output = NS(num_scheduled_tokens={'r': 3})
    scheduler._update_after_schedule(output)
    scheduler.update_from_output(output, NS(req_id_to_index={'r': 0}, sampled_token_ids=[]))
    rows = [json.loads(line) for line in next(module.WORK.glob('*.jsonl')).read_text().splitlines()]
    assert rows[0]['checkpoint_config_sha256']
    assert rows[-1]['queries'] == rows[-1]['uncached_prefill_tokens'] == 3
    assert rows[-1]['sampled_tokens'] == 0


def test_rejects_features_outside_the_accounting_contract(observed):
    module, config, _ = observed
    config.cache_config.kv_sharing_fast_prefill = True
    with pytest.raises(ValueError, match='Step ledger requires'):
        module.ObservedScheduler(config)
