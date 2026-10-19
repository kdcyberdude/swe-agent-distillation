"""Compose the reviewed native singleton admission with a bounded token budget."""
import json
import time

from inference_31b_request_pipeline import (
    ISOLATED_SCHEDULE, MODE, STEPS, RequestPipelineScheduler, rotate_after_scheduled,
)
from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class IsolatedBudgetScheduler(RequestPipelineScheduler):
    def schedule(self, throttle_prefills=False):
        mode = json.loads(MODE.read_text())
        isolated, budget = mode['isolated'], mode.get('token_budget', 1024)
        if type(isolated) is not bool or type(budget) is not int or budget != 1024:
            raise ValueError('Require explicit native/isolated mode and the fixed1024 budget')
        saved = self.max_num_scheduled_tokens
        if saved != 2048:
            raise ValueError('Preserve the original2048-token engine capacity')
        self.max_num_scheduled_tokens = budget
        try:
            output = (ISOLATED_SCHEDULE(self, throttle_prefills) if isolated else
                      AsyncScheduler.schedule(self, throttle_prefills))
        finally:
            self.max_num_scheduled_tokens = saved
        if output.total_num_scheduled_tokens > budget:
            raise ValueError('Native schedule exceeded its effective token budget')
        if isolated:
            rotate_after_scheduled(self.running, output.num_scheduled_tokens)
        with STEPS.open('a') as stream:
            stream.write(json.dumps(dict(
                monotonic_ns=time.monotonic_ns(), phase=mode['phase'], isolated=isolated,
                scheduled=dict(output.num_scheduled_tokens), total_tokens=output.total_num_scheduled_tokens,
                running=len(self.running), waiting=len(self.waiting),
                pipeline_batches=self.vllm_config.max_concurrent_batches, token_budget=budget))+'\n')
        return output
