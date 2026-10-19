from types import SimpleNamespace

import pytest

import inference_adk_31b_mtp4_cpu_feedback_warmed as controller


@pytest.mark.parametrize('failed', [False, True])
def test_private_warmed_binding_restores_on_success_and_failure(monkeypatch, failed):
    original = controller.mtp.configure, controller.mtp.screen, controller.mtp.native.campaign
    def run(args, spec):
        assert controller.mtp.configure is controller.configure
        assert controller.mtp.screen is controller.screen
        assert controller.mtp.native.campaign is controller.warmed.campaign
        if failed: raise ValueError('canary failure')
        return 'complete'
    monkeypatch.setattr(controller.mtp, 'run', run)
    if failed:
        with pytest.raises(ValueError, match='canary failure'): controller.run(None, {})
    else: assert controller.run(None, {}) == 'complete'
    assert (controller.mtp.configure, controller.mtp.screen, controller.mtp.native.campaign) == original


def test_actual_normalization_keeps_native_configuration_and_marks_warmup(monkeypatch):
    def configure(benchmark, spec, cache):
        benchmark.normalize = lambda *args: dict(native_policy=spec['policy'])
    monkeypatch.setattr(controller, 'CONFIGURE', configure)
    benchmark = SimpleNamespace()
    controller.configure(benchmark, dict(policy='unchanged'), None)
    assert benchmark.normalize({}) == dict(native_policy='unchanged', measurement_warmup_seconds=300)


def test_canary_clock_does_not_start_native_observer_window(tmp_path, monkeypatch):
    ticks = []
    def observed_clock():
        ticks.append(100.)
        return 100.
    def campaign(*args, clock):
        assert ticks == []
        assert clock() == 100.
        return dict(campaign_start_monotonic=100., measured_start_monotonic=400.,
            measured_end_monotonic=1000., measured_minutes=16.)
    def screen(selected, config, directory, worker, *, clock, spec):
        assert clock() == 50. and ticks == []
        return controller.mtp.native.campaign(selected, config, directory, worker, clock=clock)
    monkeypatch.setattr(controller.time, 'monotonic', lambda: 50.)
    monkeypatch.setattr(controller.warmed, 'campaign', campaign)
    monkeypatch.setattr(controller, 'SCREEN', screen)
    original = controller.mtp.native.campaign
    result = controller.screen([], {}, tmp_path, None, clock=observed_clock, spec={})
    assert result['measured_minutes'] == 15. and result['canary_and_native_minutes'] == 16.
    assert controller.mtp.native.campaign is original
