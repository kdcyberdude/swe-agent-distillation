import json
from types import SimpleNamespace

import pytest

import inference_adk_31b_mtp4_pairs_native as driver


def test_missing_retained_proof_stops_before_model_controller(monkeypatch):
    called = []
    monkeypatch.setattr(driver.base,'run',lambda *a:called.append(a))
    with pytest.raises(KeyError): driver.run(None,{})
    assert not called


def test_fresh_canary_failure_stops_before_actors(monkeypatch,tmp_path):
    monkeypatch.setattr(driver,'retained_numerics',lambda spec:{})
    monkeypatch.setattr(driver.base.mtp,'NATIVE_SCREEN',lambda *a,**k:dict(initialization_and_native_MTP_proof_passed=False))
    called = []; monkeypatch.setattr(driver.base,'campaign',lambda *a,**k:called.append(a))
    with pytest.raises(ValueError,match='Fresh original public8'):
        driver.screen(None,{},tmp_path,None,clock=lambda:0,spec={})
    assert not called and not (tmp_path/'retained_pair_numerics.json').exists()


def test_run_restores_native_bindings_on_failure(monkeypatch):
    monkeypatch.setattr(driver,'retained_numerics',lambda spec:{})
    before = driver.base.configure,driver.base.screen
    def fail(*a):
        assert driver.base.configure is driver.pairs.configure and driver.base.screen is driver.screen
        raise RuntimeError('native failure')
    monkeypatch.setattr(driver.base,'run',fail)
    with pytest.raises(RuntimeError): driver.run(None,{})
    assert (driver.base.configure,driver.base.screen) == before
