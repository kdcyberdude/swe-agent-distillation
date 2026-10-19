import json
from types import SimpleNamespace

import pytest

import inference_adk_31b_mtp4_decode_pairs as driver


def test_only_scheduler_changes_in_normalized_command(monkeypatch):
    monkeypatch.setattr(driver,'CONFIGURE',lambda *args:None)
    benchmark = SimpleNamespace(normalize=lambda c,prepared=None:c)
    driver.configure(benchmark,{},None)
    config = dict(vllm_extra_args=['--scheduler-cls',driver.base.SCHEDULER,
        '--worker-extension-cls',driver.base.EXTENSION])
    assert benchmark.normalize(config) is config
    assert config['vllm_extra_args'] == ['--scheduler-cls',driver.SCHEDULER,
        '--worker-extension-cls',driver.base.EXTENSION]


def test_original_numerical_failure_stops_before_dispatch_witness(monkeypatch,tmp_path):
    def fail(*a,**k): raise ArithmeticError('original numerical gate')
    monkeypatch.setattr(driver,'SCREEN',fail)
    with pytest.raises(ArithmeticError,match='original numerical gate'):
        driver.frozen_screen(None,{},tmp_path,None,clock=lambda:0,spec={})
    assert not (tmp_path/'decode_pair_frozen_witness.json').exists()


def test_M10_positive_witness_is_required_before_actor_admission(monkeypatch,tmp_path):
    monkeypatch.setattr(driver,'SCREEN',lambda *a,**k:{})
    row = dict(phase='isolated6',scheduled=dict(a=5),total_tokens=5)
    (tmp_path/'request_pipeline_steps.jsonl').write_text(json.dumps(row)+'\n')
    with pytest.raises(AssertionError):
        driver.frozen_screen(None,{},tmp_path,None,clock=lambda:0,spec={})
    assert not (tmp_path/'decode_pair_frozen_witness.json').exists()


def test_controller_bindings_restore_after_failure(monkeypatch):
    original = driver.base.configure,driver.base.SCREEN
    def fail(*args):
        assert driver.base.configure is driver.configure and driver.base.SCREEN is driver.frozen_screen
        raise RuntimeError('native controller failure')
    monkeypatch.setattr(driver.base,'run',fail)
    with pytest.raises(RuntimeError): driver.run(None,{})
    assert (driver.base.configure,driver.base.SCREEN) == original
