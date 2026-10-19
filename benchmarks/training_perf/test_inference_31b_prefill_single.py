import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace
from unittest.mock import patch

import pytest


def fixture(root):
    mode,steps=root/'mode.json',root/'steps.jsonl'
    def dispatch(self,selected,kind,throttle):
        self.calls.append((kind,self.max_num_scheduled_tokens,throttle))
        if self.fail:raise RuntimeError('native failure')
        for key,n in selected.items():self.requests[key].num_computed_tokens+=n
        return SimpleNamespace(num_scheduled_tokens=selected,total_num_scheduled_tokens=sum(selected.values()))
    class Native:
        def schedule(self,throttle=False):return dispatch(self,dict(self.planned),'native',throttle)
    def single(self,throttle=False):return dispatch(self,dict(list(self.planned.items())[:1]),'single',throttle)
    def rotate(running,selected):
        if selected:
            i=next(i for i,r in enumerate(running) if r.request_id in selected);running[:]=running[i+1:]+running[:i+1]
    parent=ModuleType('inference_31b_request_pipeline');parent.MODE=mode;parent.STEPS=steps
    parent.ISOLATED_SCHEDULE=single;parent.rotate_after_scheduled=rotate;parent.RequestPipelineScheduler=Native
    native=ModuleType('vllm.v1.core.sched.async_scheduler');native.AsyncScheduler=Native
    loader=importlib.util.spec_from_file_location('prefill_single_CPU',Path(__file__).with_name('inference_31b_prefill_single.py'))
    module=importlib.util.module_from_spec(loader)
    with patch.dict(sys.modules,{'inference_31b_request_pipeline':parent,'vllm.v1.core.sched.async_scheduler':native}):loader.loader.exec_module(module)
    obj=module.PrefillSingleScheduler();obj.max_num_scheduled_tokens=2048;obj.max_num_running_reqs=6
    obj.requests={k:SimpleNamespace(request_id=k,num_prompt_tokens=2048,num_computed_tokens=2048) for k in ('a','b')}
    obj.running=list(obj.requests.values());obj.waiting=[];obj.skipped_waiting=[];obj.calls=[];obj.fail=False
    obj.vllm_config=SimpleNamespace(max_concurrent_batches=7);obj.planned=dict(a=1,b=1)
    mode.write_text(json.dumps(dict(phase='mixed6',isolated=False,token_budget=1024)))
    return module,obj,mode,steps


def test_prefill_chunks_stay_single_then_ready_decode_requests_batch(tmp_path):
    module,obj,mode,steps=fixture(tmp_path);obj.requests['a'].num_computed_tokens=0
    obj.planned=dict(a=1024,b=1)
    for _ in range(2):assert obj.schedule(True).num_scheduled_tokens==dict(a=1024)
    obj.planned=dict(a=1,b=1);assert obj.schedule(True).num_scheduled_tokens==dict(a=1,b=1)
    assert obj.max_num_scheduled_tokens==2048 and obj.calls==[('single',1024,True)]*2+[('native',1024,True)]
    rows=list(map(json.loads,steps.read_text().splitlines()))
    assert [r['scheduled_prefill_ids'] for r in rows]==[['a'],['a'],[]]
    assert [r['used_single_request_schedule'] for r in rows]==[True,True,False]
    assert rows[0]['token_state_before']['a']==dict(computed=0,prompt=2048)


@pytest.mark.parametrize('queue',['waiting','skipped_waiting'])
def test_eligible_waiting_prefill_uses_single_admission(tmp_path,queue):
    module,obj,_,_=fixture(tmp_path);getattr(obj,queue).append('pending')
    assert module.needs_single_request(obj)
    assert len(obj.schedule().num_scheduled_tokens)==1


def test_full_running_capacity_allows_decode_batch_despite_waiting_work(tmp_path):
    module,obj,_,_=fixture(tmp_path);obj.max_num_running_reqs=2;obj.waiting=['pending']
    assert not module.needs_single_request(obj) and len(obj.schedule().num_scheduled_tokens)==2


@pytest.mark.parametrize('prefill',[False,True])
def test_native_exception_restores_capacity_without_reordering(tmp_path,prefill):
    _,obj,_,steps=fixture(tmp_path);obj.fail=True
    if prefill:obj.requests['a'].num_computed_tokens=0
    before=list(obj.running)
    with pytest.raises(RuntimeError):obj.schedule()
    assert obj.max_num_scheduled_tokens==2048 and obj.running==before and not steps.exists()


def test_invalid_mode_rejected_before_native_call(tmp_path):
    _,obj,mode,steps=fixture(tmp_path);mode.write_text(json.dumps(dict(phase='mixed6',isolated=True,token_budget=1024)))
    with pytest.raises(ValueError):obj.schedule()
    assert not obj.calls and not steps.exists()
