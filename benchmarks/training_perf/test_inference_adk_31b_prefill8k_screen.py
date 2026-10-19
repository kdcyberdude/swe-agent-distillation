import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import inference_adk_31b_prefill8k_screen as controller


@pytest.mark.parametrize('fault',[None,'capacity','scheduler'])
def test_changes_only_declared_capacity_and_scheduler_before_startup(tmp_path,monkeypatch,fault):
    first=tmp_path/'inference_31b_request_pipeline.py';first.write_text('CPU fixture')
    second=tmp_path/'inference_31b_prefill8k.py';second.write_text('CPU fixture')
    spec=dict(prefill_scheduler_module=str(second),prefill_scheduler_module_sha256=controller.sha(second),scheduler_module=str(first))
    flags=['--max-num-batched-tokens','2048','--seed','42']
    benchmark=SimpleNamespace(normalize=lambda c,p:dict(vllm_extra_args=list(flags)))
    monkeypatch.setattr(controller.pipeline,'contract',lambda _:None)
    def configure(b,s,c):
        base=b.normalize
        def wrapped(*a):
            value=base(*a);value['vllm_extra_args']+=['--scheduler-cls','inference_31b_request_pipeline.RequestPipelineScheduler']
            if fault=='capacity':value['vllm_extra_args'][1]='4096'
            if fault=='scheduler':value['vllm_extra_args'][-1]='different'
            return value
        b.normalize=wrapped
    monkeypatch.setattr(controller.pipeline,'configure',configure)
    class Boundary(Exception):pass
    def native(args,settings,configure):
        configure(benchmark);value=benchmark.normalize({},None)
        assert value['vllm_extra_args']==['--max-num-batched-tokens','8192','--seed','42',
            '--scheduler-cls','inference_31b_prefill8k.Prefill8kScheduler']
        raise Boundary
    monkeypatch.setattr(controller.pipeline.native,'run',native)
    with pytest.raises(ValueError if fault else Boundary):controller.run(None,spec)
    assert flags==['--max-num-batched-tokens','2048','--seed','42']
