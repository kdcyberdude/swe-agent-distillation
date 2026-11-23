from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'official_adk'))
from context_monitor import ContextMonitor, SUMMARY, SummaryContextError


def monitor(tmp_path):
    episode = tmp_path / 'episode'
    episode.mkdir(exist_ok=True)
    return ContextMonitor(tmp_path / 'state', episode, 'fixture-model', 32768, 24000)


def test_backoff_is_persistent_and_concurrent_stale_failures_only_lower_one_step(tmp_path):
    value = monitor(tmp_path)
    with ThreadPoolExecutor(max_workers=6) as pool:
        assert list(pool.map(lambda _: value.failure('overflow', 24000), range(6))) == [23000] * 6
    assert monitor(tmp_path).threshold() == 23000
    value.failure('overflow', 23000)
    assert value.threshold() == 22000
    assert value.state()['backoffs'] == 2


def test_summary_preflight_and_truncation_lower_threshold_but_other_errors_do_not(tmp_path):
    value = monitor(tmp_path)
    token = SUMMARY.set(dict(threshold=24000))
    try:
        with pytest.raises(SummaryContextError):
            value.preflight(32500)
        assert value.threshold() == 23000
        value.error(RuntimeError('connection refused'), 100)
        assert value.threshold() == 23000
    finally:
        SUMMARY.reset(token)


@pytest.mark.parametrize('reason,prompt,generated,success', [
    ('stop', 24000, 1000, True), ('length', 24000, 8000, False), ('stop', 32000, 1000, False),
])
def test_actual_summary_usage_and_finish_reason_are_checked(tmp_path, reason, prompt, generated, success):
    value = monitor(tmp_path)
    response = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=generated),
        choices=[SimpleNamespace(finish_reason=reason)], model_dump=lambda **kwargs: {'retained_summary': 'fixture'})
    token = SUMMARY.set(dict(threshold=24000))
    try:
        if success:
            value.response(response, prompt)
            assert value.state()['successful_summaries'] == 0
            value.complete(SUMMARY.get())
            assert value.state()['successes_since_backoff'] == 1
            assert value.threshold() == 24000
        else:
            with pytest.raises(SummaryContextError):
                value.response(response, prompt)
            assert value.threshold() == 23000
    finally:
        SUMMARY.reset(token)
    rows = [json.loads(line) for line in (tmp_path / 'episode/compaction_monitor.jsonl').read_text().splitlines()]
    assert rows[-1]['type'] == ('summary_completed' if success else 'context_failure')


def test_actor_calls_are_not_mistaken_for_summaries_and_floor_is_bounded(tmp_path):
    value = monitor(tmp_path)
    value.response(SimpleNamespace(), 100)
    assert value.state()['successful_summaries'] == 0
    for threshold in range(24000, 0, -1000):
        value.failure('overflow', threshold)
    assert value.threshold() == 1000


def test_adaptive_local_settings_start_at24000_without_changing_competition_defaults():
    from local_settings import validate, DEFAULTS
    assert validate(DEFAULTS | dict(adaptive_compaction=True, competition_settings=False))['compaction_tokens'] == 24000
    assert validate(DEFAULTS | dict(competition_settings=True))['compaction_tokens'] == 14336
    with pytest.raises(ValueError, match='local host settings'):
        validate(DEFAULTS | dict(adaptive_compaction=True, competition_settings=True))
