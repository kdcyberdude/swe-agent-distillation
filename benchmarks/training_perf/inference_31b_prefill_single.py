"""Preserve singleton prefill chunks; allow native decode-only request batches."""
import json
import time

from inference_31b_request_pipeline import (
    ISOLATED_SCHEDULE,MODE,STEPS,RequestPipelineScheduler,rotate_after_scheduled,
)
from vllm.v1.core.sched.async_scheduler import AsyncScheduler


def needs_single_request(scheduler):
    if any(r.num_computed_tokens<r.num_prompt_tokens for r in scheduler.running):return True
    return bool(scheduler.waiting or scheduler.skipped_waiting) and len(scheduler.running)<scheduler.max_num_running_reqs


class PrefillSingleScheduler(RequestPipelineScheduler):
    def schedule(self,throttle_prefills=False):
        mode=json.loads(MODE.read_text())
        budget=mode.get('token_budget',1024)
        if mode['isolated'] is not False or type(budget)!=int or budget!=1024 or mode['phase'] not in ('startup','serial_before','mixed6','serial_after'):
            raise ValueError('Require declared native global policy,1K budget and matched phases')
        enabled=mode['phase']=='mixed6';single=enabled and needs_single_request(self)
        before={k:dict(computed=r.num_computed_tokens,prompt=r.num_prompt_tokens) for k,r in self.requests.items()}
        saved=self.max_num_scheduled_tokens
        if saved!=2048:raise ValueError('Preserve the original2048-token engine capacity')
        self.max_num_scheduled_tokens=1024
        try:
            output=ISOLATED_SCHEDULE(self,throttle_prefills) if single else AsyncScheduler.schedule(self,throttle_prefills)
        finally:self.max_num_scheduled_tokens=saved
        selected=dict(output.num_scheduled_tokens)
        if output.total_num_scheduled_tokens>1024 or sum(selected.values())!=output.total_num_scheduled_tokens:
            raise ValueError('Native output exceeds the effective1K budget')
        states={k:before[k] for k in selected};prefill=[k for k in selected if states[k]['computed']<states[k]['prompt']]
        if enabled and prefill and len(selected)!=1:raise ValueError('Reject mixed prefill before dispatch to workers')
        if single:rotate_after_scheduled(self.running,selected)
        with STEPS.open('a') as stream:
            stream.write(json.dumps(dict(monotonic_ns=time.monotonic_ns(),phase=mode['phase'],
                # The global request-isolation mode stays off; the selective
                # prefill admission decision is recorded separately below.
                isolated=False,prefill_guard_enabled=enabled,used_single_request_schedule=single,
                scheduled=selected,scheduled_prefill_ids=prefill,token_state_before=states,
                total_tokens=output.total_num_scheduled_tokens,running=len(self.running),waiting=len(self.waiting),
                pipeline_batches=self.vllm_config.max_concurrent_batches,token_budget=1024))+'\n')
        return output
