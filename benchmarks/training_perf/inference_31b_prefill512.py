"""Prospective512/2048 effective native budgets with the original2K capacity."""
import json
import time

from inference_31b_request_pipeline import MODE,STEPS,RequestPipelineScheduler
from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class Prefill512Scheduler(RequestPipelineScheduler):
    def schedule(self,throttle_prefills=False):
        mode=json.loads(MODE.read_text());budget=mode.get('token_budget',2048)
        if mode['isolated'] is not False or type(budget)!=int or budget not in (512,2048):raise ValueError('Require native512/2048 budget')
        saved=self.max_num_scheduled_tokens
        if saved!=2048:raise ValueError('Preserve original2K engine capacity')
        self.max_num_scheduled_tokens=budget
        try:output=AsyncScheduler.schedule(self,throttle_prefills)
        finally:self.max_num_scheduled_tokens=saved
        if output.total_num_scheduled_tokens>budget:raise ValueError('Native scheduler exceeded effective budget')
        with STEPS.open('a') as stream:
            stream.write(json.dumps(dict(monotonic_ns=time.monotonic_ns(),phase=mode['phase'],isolated=False,
                scheduled=dict(output.num_scheduled_tokens),total_tokens=output.total_num_scheduled_tokens,
                running=len(self.running),waiting=len(self.waiting),pipeline_batches=self.vllm_config.max_concurrent_batches,token_budget=budget))+'\n')
        return output
