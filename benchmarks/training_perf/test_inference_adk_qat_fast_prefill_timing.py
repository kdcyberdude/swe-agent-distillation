import copy
import json
from types import SimpleNamespace as NS

import pytest
import inference_adk_qat_fast_prefill_timing as timing


class Engine:
    def __init__(self, change=None):
        self.resets, self.calls, self.change = 0, 0, change

    def reset_prefix_cache(self):
        self.resets += 1
        return True

    def generate(self, prompts, params, use_tqdm):
        self.calls += 1
        return [NS(prompt_token_ids=p['prompt_token_ids'], num_cached_tokens=0,
            metrics=None, outputs=[NS(token_ids=[2 if self.change == 'tokens' and self.calls == 2 else 1],
                finish_reason='stop')]) for p in prompts]


def test_cold_samples_reset_cache_and_preserve_warmup(tmp_path, monkeypatch):
    engine = Engine()
    clock = iter(range(8))
    monkeypatch.setattr(timing, 'perf_counter', lambda: next(clock))
    params = [NS(max_tokens=cap, temperature=t, top_p=p, seed=42) for _, cap, t, p in timing.witness.CASES[:4]]
    timing.timed_generate(engine, [3, 4], params, timing.witness.CASES[:4], tmp_path, 'native_before')
    samples = json.loads((tmp_path / 'timings.json').read_text())
    assert engine.calls == engine.resets == 4
    assert [s['warmup'] for s in samples] == [True, False, False, False]
    assert all(s['seconds'] == 1 and s['repeat_identity_passed'] for s in samples)


def test_changed_sample_is_retained_before_rejection(tmp_path):
    engine = Engine(change='tokens')
    param = NS(max_tokens=128, temperature=.2, top_p=.95, seed=42)
    with pytest.raises(ValueError, match='Timing repetition changed'):
        timing.timed_generate(engine, [3], [param], timing.witness.CASES[4:], tmp_path, 'fast_prefill')
    samples = json.loads((tmp_path / 'timings.json').read_text())
    assert len(samples) == 2 and not samples[-1]['repeat_identity_passed']
    assert engine.resets == 0


def samples():
    row = dict(prompt_tokens=100, cached_tokens=50, generated_tokens=3, output_token_ids=[1, 2, 3],
        finish_reason='stop', metrics=None)
    return [dict(phase=name, group=group, repeat=repeat, warmup=repeat == 0,
        seconds=(100 if repeat == 0 else 1 if name == 'fast_prefill' else 2),
        repeat_identity_passed=True, responses=[copy.deepcopy(row)])
        for name, _ in timing.witness.PHASES for group in ('cold', 'cached') for repeat in range(4)]


def test_summary_excludes_warmup_and_uses_both_native_controls():
    result = timing.summarize(samples())
    assert result['passed'] and result['measured_samples'] == 18
    assert all(g['speedup_vs_native_before'] == g['speedup_vs_native_after'] == 2 for g in result['groups'])


def test_different_cache_work_disqualifies_timing():
    rows = samples()
    rows[-1]['responses'][0]['cached_tokens'] = 51
    result = timing.summarize(rows)
    assert not result['passed'] and not result['groups'][1]['outputs_stops_cache_work_matched']


def test_missing_timing_sample_is_rejected():
    with pytest.raises(AssertionError):
        timing.summarize(samples()[:-1])
