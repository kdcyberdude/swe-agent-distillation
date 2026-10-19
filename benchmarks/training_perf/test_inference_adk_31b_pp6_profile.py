import io
import json
from types import SimpleNamespace

import pytest

import inference_adk_31b_pp6_profile as profile


def reply(prompt, *, changed=False, cached=0):
    return dict(choices=[dict(index=0, token_ids=[2 if changed else 1]*128,
        text='same', finish_reason='length', logprobs=dict(top_logprobs=[
            {str(i): float(i) for i in range(5)} for _ in range(128)]))],
        usage=dict(prompt_tokens=len(prompt), completion_tokens=128,
            prompt_tokens_details=dict(cached_tokens=cached)))


@pytest.mark.parametrize('fault', [None, 'tokens', 'cache', 'preemption', 'timing', 'http'])
def test_bounded_profile_checks_outputs_counters_and_stops_after_failed_http(tmp_path, monkeypatch, fault):
    data = tmp_path/'data.json'
    data.write_text(json.dumps(dict(sessions=[dict(turns=[dict(prompt_token_ids=[i,t])
        for t in range(3)]) for i in range(6)])))
    reference = tmp_path/'reference.jsonl'
    reference.write_text(''.join(json.dumps(dict(phase='before', session=i, turn=t,
        reply=reply([i,t])))+'\n' for i in range(6) for t in range(3)))
    spec = dict(data=str(data), history_reference=str(reference), serving_gpu_uuids=[])
    folder = tmp_path/'run'
    folder.mkdir()
    (tmp_path/'config.json').write_text('{}')
    monkeypatch.setattr(profile, 'coefficients', lambda _: {})
    monkeypatch.setattr(profile, 'request_flops', lambda *a: dict(total=1))
    monkeypatch.setattr(profile.b1, 'actual_workers', lambda _: [])
    state = dict(calls=0, profiling=False)
    lifecycle = []
    def post(port, route, payload=None):
        if route != 'v1/completions':
            lifecycle.append(route)
            state['profiling'] = route == 'start_profile'
            return
        if fault == 'http' and state['profiling']:
            raise RuntimeError('failed HTTP')
        state['calls'] += 1
        assert payload['max_tokens'] == payload['min_tokens'] == 128
        assert payload['seed'] == 42 and payload['logprobs'] == 5
        return reply(payload['prompt'], changed=fault=='tokens' and state['profiling'],
            cached=int(fault=='cache' and state['profiling']))
    def metrics(*a, **kw):
        n = state['calls']
        return io.BytesIO(('vllm:num_preemptions_total{engine="0"} '+str(int(fault=='preemption'))+'\n'+
            ''.join(f'vllm:{name}_{suffix}{{engine="0"}} {n}\n'
                for name in ('request_prefill_time_seconds','request_decode_time_seconds')
                for suffix in ('sum','count') if fault!='timing')).encode())
    monkeypatch.setattr(profile, 'post', post)
    monkeypatch.setattr(profile, 'urlopen', metrics)
    tick = iter(range(100))
    invoke = lambda: profile.screen([], dict(model='31b', model_dir=str(tmp_path), port=1),
        folder, None, clock=lambda: next(tick), spec=spec)
    if fault:
        with pytest.raises((ValueError, RuntimeError)):
            invoke()
    else:
        result = invoke()
        assert result['profile_preserves_frozen_outputs'] and state['calls']==7
        assert not result['valid_10minute_workload'] and not result['promoted']
        assert lifecycle == ['start_profile','stop_profile']
    if 'start_profile' in lifecycle:
        assert lifecycle[-1] == 'stop_profile' and not state['profiling']
    assert len((folder/'pp6_profile/responses.jsonl').read_text().splitlines()) == state['calls']


def test_launch_adds_only_bounded_profiler_and_preserves_hardware_observer(monkeypatch):
    monkeypatch.setattr(profile, 'contract', lambda _: None)
    monkeypatch.setattr(profile.qualified, 'configure', lambda *a: None)
    observer = profile.native.observe_campaign
    flags = ['--seed', '42']
    benchmark = SimpleNamespace(normalize=lambda c,p: dict(vllm_extra_args=flags))
    def native(args, spec, configure):
        configure(benchmark)
        c = benchmark.normalize({}, None)
        assert c['vllm_extra_args'][:-2] == flags
        profiler = json.loads(c['vllm_extra_args'][-1])
        assert profiler['max_iterations']==25 and profiler['ignore_frontend']
        assert not profiler['torch_profiler_with_stack'] and not profiler['torch_profiler_with_memory']
        assert profile.native.observe_campaign is observer
        raise RuntimeError('stop before startup')
    monkeypatch.setattr(profile.native, 'run', native)
    monkeypatch.setattr(profile.runpy, 'run_path', lambda _: dict(retain=lambda *a: None))
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as output:
        with pytest.raises(RuntimeError, match='stop before startup'):
            profile.run(SimpleNamespace(output=__import__('pathlib').Path(output)),
                dict(serving_gpu_uuids=[], retainer='CPU fixture'))
    assert flags == ['--seed', '42']
