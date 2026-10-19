import json
from types import SimpleNamespace

import pytest

import inference_adk_31b_mtp4_attention_screen as screen


def test_normalized_command_swaps_only_extension(monkeypatch):
    monkeypatch.setattr(screen,'CONFIGURE',lambda *a:None)
    benchmark = SimpleNamespace(normalize=lambda value,prepared=None:value)
    screen.configure(benchmark,{},None)
    value = dict(vllm_extra_args=['--max-num-seqs','12','--worker-extension-cls',screen.base.EXTENSION])
    assert benchmark.normalize(value) is value
    assert value['vllm_extra_args'] == ['--max-num-seqs','12','--worker-extension-cls',screen.EXTENSION]


def test_first_numerical_failure_stops_before_cross_reference_or_actors(monkeypatch,tmp_path):
    calls = []
    monkeypatch.setattr(screen.base.history,'post',lambda *a:calls.append(a) or dict(results=[
        dict(installed=True,native_delegate=True,kernel_bodies_unchanged=True) for _ in range(6)]))
    def fail(*a,**k): raise ArithmeticError('original gate failed')
    monkeypatch.setattr(screen.base,'SCREEN',fail)
    with pytest.raises(ArithmeticError,match='original gate failed'):
        screen.screen(None,dict(port=1),tmp_path,None,clock=lambda:0,spec={})
    assert len(calls) == 1 and (tmp_path/'attention_before_witness.json').exists()


def test_installer_restored_after_controller_failure(monkeypatch):
    before = screen.base.configure,screen.base.screen
    def fail(*a):
        assert screen.base.configure is screen.configure and screen.base.screen is screen.screen
        raise RuntimeError('original controller failure')
    monkeypatch.setattr(screen.base,'run',fail)
    with pytest.raises(RuntimeError,match='original controller failure'): screen.run(None,{})
    assert (screen.base.configure,screen.base.screen) == before
