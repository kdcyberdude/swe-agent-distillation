import pytest
from types import SimpleNamespace

import inference_adk_31b_mtp4_pairs_warmed as driver


def test_fresh_gate_does_not_start_native_observer(monkeypatch, tmp_path):
    ticks = []
    def observed():
        ticks.append(100.)
        return 100.
    def campaign(*args, clock):
        assert not ticks and clock() == 100.
        return dict(campaign_start_monotonic=100., measured_start_monotonic=400., measured_end_monotonic=1000., measured_minutes=17.)
    def screen(selected, config, directory, worker, *, clock, spec):
        assert clock() == 50. and not ticks
        return driver.pairs.base.campaign(selected, config, directory, worker, clock=clock)
    monkeypatch.setattr(driver.time, 'monotonic', lambda: 50.)
    monkeypatch.setattr(driver, 'campaign', campaign)
    monkeypatch.setattr(driver.pairs, 'screen', screen)
    original = driver.pairs.base.campaign
    result = driver.screen([], {}, tmp_path, None, clock=observed, spec={})
    assert result['measured_minutes'] == 15. and result['canary_and_native_minutes'] == 17.
    assert driver.pairs.base.campaign is original


def test_normalization_retains_paired_configuration(monkeypatch):
    monkeypatch.setattr(driver.pairs.pairs, 'configure', lambda b,s,c: setattr(b,'normalize',lambda *a:dict(policy='pairs')))
    benchmark = SimpleNamespace()
    driver.configure(benchmark, {}, None)
    assert benchmark.normalize({}) == dict(policy='pairs', measurement_warmup_seconds=300)


@pytest.mark.parametrize('fail', [False, True])
def test_restores_bindings_and_keeps_retained_gate(monkeypatch, fail):
    checked = []
    monkeypatch.setattr(driver.pairs,'retained_numerics',lambda s:checked.append(s))
    before = driver.pairs.base.configure, driver.pairs.base.screen
    def run(*args):
        assert checked == [{}]
        assert (driver.pairs.base.configure,driver.pairs.base.screen) == (driver.configure,driver.screen)
        if fail: raise ValueError('native failure')
        return 'done'
    monkeypatch.setattr(driver.pairs.base,'run',run)
    if fail:
        with pytest.raises(ValueError,match='native failure'): driver.run(None,{})
    else: assert driver.run(None,{}) == 'done'
    assert (driver.pairs.base.configure,driver.pairs.base.screen) == before
