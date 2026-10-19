import io
import json
import threading

import pytest

import inference_adk_31b_natural_pipeline as screen
import inference_adk_metrics_10m as metrics
from test_inference_adk_31b_cast_policy_prefix import rows


@pytest.mark.parametrize('fault', [None, 'tokens', 'logprob', 'cache', 'preemption'])
def test_natural_stopping_concurrency_and_failure_preservation(tmp_path, monkeypatch, fault):
    data = tmp_path/'data.json'
    data.write_text(json.dumps(dict(maximum_output_tokens=2048,
        sessions=[dict(turns=[dict(prompt_token_ids=[i, 2])]) for i in range(6)])))
    monkeypatch.setattr(screen.pipeline.b1, 'actual_workers', lambda _: [])
    monkeypatch.setattr(screen.partition, 'verify_placement', lambda *a: None)
    monkeypatch.setattr(screen, 'wait_for_board_tail', lambda *a: {})
    monkeypatch.setattr(screen, 'urlopen', lambda *a, **kw: io.BytesIO(
        ('vllm:num_preemptions_total{engine="0"} '+str(int(fault == 'preemption'))+'\n').encode()))
    lock = threading.Lock(); barrier = threading.Barrier(6); calls = []
    def post(port, route, payload):
        if route == 'collective_rpc':
            return dict(results=rows())
        mode = json.loads((tmp_path/'request_pipeline_mode.json').read_text())
        assert payload['max_tokens'] == 2048 and 'min_tokens' not in payload and 'ignore_eos' not in payload
        assert payload['seed'] == 42 and payload['temperature'] == 0.
        parallel = mode['isolated']
        if parallel:
            barrier.wait(timeout=5)
        n = 3+payload['prompt'][0]
        choice = dict(index=0, token_ids=[2 if parallel and fault == 'tokens' else 1]*n,
            text='natural', finish_reason='stop', logprobs=dict(top_logprobs=[{str(i):float(i) for i in range(5)} for _ in range(n)]))
        if parallel and fault == 'logprob':
            choice['logprobs']['top_logprobs'][0]['0'] = .0006
        with lock:
            calls.append(mode['phase'])
            with (tmp_path/'request_pipeline_steps.jsonl').open('a') as f:
                f.write(json.dumps(mode | dict(total_tokens=1, scheduled={'r':1}, pipeline_batches=7, running=6 if parallel else 1))+'\n')
        return dict(choices=[choice], usage=dict(prompt_tokens=2, completion_tokens=n,
            prompt_tokens_details=dict(cached_tokens=int(parallel and fault == 'cache'))))
    monkeypatch.setattr(screen, 'post', post)
    spec = dict(data=str(data), data_sha256=screen.sha(data), serving_gpu_uuids=[], pp_layer_partition=[])
    closed = []
    class Observer:
        def __init__(self, *a, **kw): pass
        def start(self): pass
        def close(self): closed.append(True)
    for name in ('HardwareCollectors', 'Sampler', 'ServerSamples'):
        monkeypatch.setattr(metrics, name, Observer)
    monkeypatch.setattr(metrics, 'wait_for_samples', lambda *a: None)
    config = dict(port=1, model='31b', minutes=10)
    invoke = lambda: metrics.observe_campaign(lambda *a, **kw: screen.screen(*a, **kw, spec=spec),
        [], config, tmp_path, None, [])
    if fault:
        with pytest.raises(ValueError):
            invoke()
        assert 'serial_after' not in calls
    else:
        result = invoke()
        assert result['frozen_natural_history_screen_passed'] and len(calls) == 18
        assert result['generated_token_counts']['isolated6'] == [3, 4, 5, 6, 7, 8]
        assert not result['natural_reply_at_least512_tokens_observed']
        assert not result['sustained_50pct_qualified'] and not result['ADK_actor_executed']
        assert result['budget_exhausted'] is False
    path = tmp_path/'natural_pipeline/responses.jsonl'
    assert len(path.read_text().splitlines()) == len(calls)
    assert len(closed) == 3
    window = json.loads((tmp_path/'performance/window.json').read_text())
    assert 'cleanup_after' in window
