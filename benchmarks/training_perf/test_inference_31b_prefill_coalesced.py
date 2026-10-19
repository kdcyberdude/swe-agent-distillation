import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from test_inference_31b_prefill_single import fixture


def setup(root):
    base,obj,mode,steps=fixture(root)
    loader=importlib.util.spec_from_file_location('coalesced_CPU',Path(__file__).with_name('inference_31b_prefill_coalesced.py'))
    module=importlib.util.module_from_spec(loader)
    with patch.dict(sys.modules,{'inference_31b_prefill_single':base}):loader.loader.exec_module(module)
    module.LOG=root/'coalescing.jsonl';obj.__class__=module.PrefillCoalescedScheduler;obj.current_step=0
    for request in obj.running:
        request.num_output_placeholders=0;request.num_tokens_with_spec=2049;request.max_tokens=2048
        request.next_decode_eligible_step=1 if request.request_id=='a' else 2
    native=base.AsyncScheduler.schedule
    original_single=base.ISOLATED_SCHEDULE
    def single(self,throttle=False):
        self.current_step+=1
        return original_single(self,throttle)
    base.ISOLATED_SCHEDULE=single
    def schedule(self,throttle=False):
        self.current_step+=1
        if not self.max_num_scheduled_tokens:
            self.calls.append(('empty',0,throttle));return SimpleNamespace(total_num_scheduled_tokens=0,num_scheduled_tokens={})
        planned=self.planned
        self.planned={k:n for k,n in planned.items() if self.requests[k].next_decode_eligible_step<=self.current_step}
        try:return native(self,throttle)
        finally:self.planned=planned
    base.AsyncScheduler.schedule=schedule
    return module,base,obj,mode


def test_one_native_empty_step_aligns_cohort_without_changing_eligibility(tmp_path):
    module,base,obj,_=setup(tmp_path);original=base.AsyncScheduler
    first=obj.schedule();assert first.total_num_scheduled_tokens==0 and obj.current_step==1
    assert [r.next_decode_eligible_step for r in obj.running]==[1,2]
    second=obj.schedule();assert second.num_scheduled_tokens==dict(a=1,b=1)
    assert obj.max_num_scheduled_tokens==2048 and base.AsyncScheduler is original
    rows=list(map(json.loads,module.LOG.read_text().splitlines()));assert [r['coalesced_empty'] for r in rows]==[True,False]


def test_five_empty_step_bound_forces_progress(tmp_path):
    _,_,obj,_=setup(tmp_path);obj.requests['b'].next_decode_eligible_step=100
    for _ in range(5):assert obj.schedule().total_num_scheduled_tokens==0
    assert obj.schedule().total_num_scheduled_tokens>0 and obj._coalescing_ticks==0


def test_native_exception_restores_module_binding_and_both_capacity_levels(tmp_path):
    _,base,obj,_=setup(tmp_path);original=base.AsyncScheduler
    def failed(*args):raise RuntimeError('native failure')
    original.schedule=failed
    with pytest.raises(RuntimeError):obj.schedule()
    assert base.AsyncScheduler is original and obj.max_num_scheduled_tokens==2048


@pytest.mark.parametrize('fault',['one_request','no_future','at_output_cap','prefill'])
def test_no_deferral_when_no_eligible_partner_can_join(tmp_path,fault):
    _,_,obj,_=setup(tmp_path)
    if fault=='one_request':obj.running=obj.running[:1]
    if fault=='no_future':obj.requests['b'].num_tokens_with_spec=2048
    if fault=='at_output_cap':
        r=obj.requests['b'];r.num_output_placeholders=1;r.num_computed_tokens=4095;r.num_tokens_with_spec=4095
    if fault=='prefill':obj.requests['b'].num_computed_tokens=0
    assert obj.schedule().total_num_scheduled_tokens>0
