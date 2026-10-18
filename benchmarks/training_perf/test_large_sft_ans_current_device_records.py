from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_ans_current_device_records as records
from benchmarks.training_perf import large_sft_ans_current_device_probe as probe


@pytest.mark.parametrize('device',[1,2])
def test_callback_scope_contains_only_the_selected_new_rank_device(monkeypatch,device):
    torch=SimpleNamespace(cuda=SimpleNamespace(current_device=lambda:device));nvcomp=object();sentinel=object();calls=[]
    def binding(*args):calls.append(args);return sentinel
    monkeypatch.setattr(records,'allocation',SimpleNamespace(binding=binding))
    assert records.current_binding(torch,nvcomp,[3,0]) is sentinel
    assert calls==[(torch,nvcomp,[device])]


def test_gpu6_and_unexpected_inherited_scope_are_rejected_before_binding(monkeypatch):
    def binding(*args):raise RuntimeError('must not open allocation scope')
    monkeypatch.setattr(records,'allocation',SimpleNamespace(binding=binding))
    with pytest.raises(AssertionError):records.current_binding(SimpleNamespace(cuda=SimpleNamespace(current_device=lambda:6)),None,[3,0])
    with pytest.raises(AssertionError):records.current_binding(None,None,[1,2])


def test_initialization_and_all_bitword_controls_keep_their_original_code():
    original=records.parent.Original.initialize
    assert records.initialize.__code__ is original.__code__
    assert all(records.initialize.__globals__[k] is v for k,v in original.__globals__.items() if k!='allocation')
    assert records.Backend.encode is records.parent.Backend.encode and records.Backend.decode is records.parent.Backend.decode
    assert probe.run.__code__ is probe.parent.run.__code__
