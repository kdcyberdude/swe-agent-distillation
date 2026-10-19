"""Align eligible decode cohorts with native empty dispatches; keep PP cadence."""
import json
from pathlib import Path
import time

import inference_31b_prefill_single as base

LOG=Path('/kaggle/working/decode_coalescing_steps.jsonl')


def readiness(running,next_step):
    ready=[];later=[]
    for request in running:
        if request.num_computed_tokens<request.num_prompt_tokens:continue
        if (request.num_output_placeholders>0 and request.num_computed_tokens+2-request.num_output_placeholders
                >=request.num_prompt_tokens+request.max_tokens):continue
        new=request.num_tokens_with_spec+request.num_output_placeholders-request.num_computed_tokens
        if new<=0:continue
        (ready if next_step>=request.next_decode_eligible_step else later).append(request.request_id)
    return ready,later


class PrefillCoalescedScheduler(base.PrefillSingleScheduler):
    def schedule(self,throttle_prefills=False):
        mode=json.loads(base.MODE.read_text());step=self.current_step+1
        ready,later=readiness(self.running,step)
        previous=getattr(self,'_coalescing_ticks',0)
        defer=bool(mode['phase']=='mixed6' and not base.needs_single_request(self) and len(ready)==1 and later and previous<5)
        before={r.request_id:r.next_decode_eligible_step for r in self.running}
        original=base.AsyncScheduler
        class EmptyNativeStep:
            @staticmethod
            def schedule(scheduler,throttle):
                assert scheduler.max_num_scheduled_tokens==1024
                scheduler.max_num_scheduled_tokens=0
                try:return original.schedule(scheduler,throttle)
                finally:scheduler.max_num_scheduled_tokens=1024
        # Only this process's module reference changes during its one scheduler
        # call; no native class method or imported source is modified.
        if defer:base.AsyncScheduler=EmptyNativeStep
        try:output=super().schedule(throttle_prefills)
        finally:base.AsyncScheduler=original
        assert self.current_step==step
        after={r.request_id:r.next_decode_eligible_step for r in self.running}
        if defer:
            assert output.total_num_scheduled_tokens==0 and before==after
        self._coalescing_ticks=previous+1 if defer else 0
        with LOG.open('a') as stream:
            stream.write(json.dumps(dict(monotonic_ns=time.monotonic_ns(),phase=mode['phase'],step=step,
                ready_request_ids=ready,later_request_ids=later,coalesced_empty=defer,
                consecutive_coalesced_empty_steps=self._coalescing_ticks,effective_token_budget=0 if defer else 1024,
                total_tokens=output.total_num_scheduled_tokens,scheduled=dict(output.num_scheduled_tokens),
                next_decode_eligible_before=before,next_decode_eligible_after=after))+'\n')
        return output
