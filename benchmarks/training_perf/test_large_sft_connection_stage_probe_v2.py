import inspect
from types import SimpleNamespace
import pytest

from benchmarks.training_perf import large_sft_connection_stage_probe_v2 as probe


def test_main_changes_only_query_mapping_and_retains_own_fresh_exec_path():
    before='context_resources(torch,[3],driver)'
    after="_stage_context_resources(torch,driver,plan['physical_gpu'])"
    assert probe.source().replace(after,before,1)==inspect.getsource(probe.parent.main)
    assert probe.main.__globals__['__file__']==probe.__file__
    assert probe.main.__globals__['packet_profile'] is probe.parent.packet_profile


def test_query_uses_logical_zero_and_reports_physical_identity(monkeypatch):
    calls=[]
    def query(torch,cards,driver):
        calls.append(cards);return [dict(physical_gpu=0,status=0,device=0,concurrency_limit=8,sharing_scope=0)]
    monkeypatch.setattr(probe.control,'context_resources',query)
    torch=SimpleNamespace(cuda=SimpleNamespace(device_count=lambda:1,current_device=lambda:0))
    assert probe.stage_context_resources(torch,None,3)==[dict(physical_gpu=3,logical_device=0,status=0,device=0,concurrency_limit=8,sharing_scope=0)]
    assert calls==[[0]]
    with pytest.raises(AssertionError):probe.stage_context_resources(torch,None,6)
