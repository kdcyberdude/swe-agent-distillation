import threading
from types import SimpleNamespace

import pytest

import inference_adk_31b_mtp4_lanes12_warmed as controller


@pytest.mark.parametrize('failed', [False, True])
def test_bindings_restore_after_success_and_canary_failure(monkeypatch, failed):
    original = controller.mtp.configure, controller.mtp.screen
    def run(args, spec):
        assert (controller.mtp.configure, controller.mtp.screen) == (controller.configure, controller.screen)
        if failed:
            raise ValueError('canary failure')
        return 'complete'
    monkeypatch.setattr(controller.mtp, 'run', run)
    if failed:
        with pytest.raises(ValueError, match='canary failure'):
            controller.run(None, {})
    else:
        assert controller.run(None, {}) == 'complete'
    assert (controller.mtp.configure, controller.mtp.screen) == original


def test_normalization_marks_warmup_without_changing_native_policy(monkeypatch):
    monkeypatch.setattr(controller, 'CONFIGURE', lambda b, s, c: setattr(b, 'normalize', lambda *a: dict(policy='same')))
    benchmark = SimpleNamespace()
    controller.configure(benchmark, {}, None)
    assert benchmark.normalize({}) == dict(policy='same', measurement_warmup_seconds=300)


def test_canary_time_does_not_start_native_observer(tmp_path, monkeypatch):
    ticks = []
    def observed():
        ticks.append(100.)
        return 100.
    def campaign(*args, clock):
        assert ticks == [] and clock() == 100.
        return dict(campaign_start_monotonic=100., measured_start_monotonic=400., measured_end_monotonic=1000., measured_minutes=17.)
    def screen(selected, config, directory, worker, *, clock, spec):
        assert clock() == 50. and ticks == []
        return controller.mtp.campaign(selected, config, directory, worker, clock=clock)
    monkeypatch.setattr(controller.time, 'monotonic', lambda: 50.)
    monkeypatch.setattr(controller, 'campaign', campaign)
    monkeypatch.setattr(controller, 'SCREEN', screen)
    original = controller.mtp.campaign
    result = controller.screen([], {}, tmp_path, None, clock=observed, spec={})
    assert result['measured_minutes'] == 15. and result['canary_and_native_minutes'] == 17.
    assert controller.mtp.campaign is original


def test_actual_warmed_campaign_has_twelve_lanes_and_exact_window(tmp_path):
    now = [1000.]
    barrier = threading.Barrier(12, action=lambda: now.__setitem__(0, 1900.), timeout=5)
    def worker(task, seconds):
        assert seconds == 900
        barrier.wait()
        return dict(status='complete', verification=dict(resolved=True))
    selected = [dict(number=i+1, instance_id=f'fake{i}') for i in range(12)]
    result = controller.campaign(selected, dict(task_minutes=60, agent_profile='mini-swe', model='test'), tmp_path, worker, clock=lambda: now[0])
    assert result['actor_lanes'] == result['attempted'] == result['completed'] == 12
    assert {r['lane'] for r in result['assigned_tasks']} == set(range(12))
    assert result['measured_start_monotonic'] == 1300. and result['measured_end_monotonic'] == 1900.
    assert result['post_warmup_measured_seconds'] == 600 and result['budget_exhausted']
