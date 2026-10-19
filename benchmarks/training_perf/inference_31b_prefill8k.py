"""One bounded native prefill-budget experiment; original kernels and QAT values."""
import json
import time

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from inference_31b_request_pipeline import ISOLATED_SCHEDULE,MODE,STEPS,rotate_after_scheduled,validate_runner


def budget(isolated):
    if type(isolated) is not bool:raise ValueError('Require an explicit native/candidate selector')
    return 8192 if isolated else 2048


class Prefill8kScheduler(AsyncScheduler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if (self.parallel_config.tensor_parallel_size!=1 or self.parallel_config.pipeline_parallel_size!=6
                or self.parallel_config.data_parallel_size!=1 or not self.scheduler_config.async_scheduling
                or self.max_num_running_reqs!=6 or self.max_num_scheduled_tokens!=8192
                or self.scheduler_config.max_num_batched_tokens!=8192 or self.cache_config.enable_prefix_caching
                or self.vllm_config.speculative_config is not None or self.max_model_len!=32768):
            raise ValueError('Require original PP6/TP1/DP1/async/maxseq6/APCoff/32K with explicit8192 capacity')
        validate_runner(self.vllm_config)

    def schedule(self,throttle_prefills=False):
        mode=json.loads(MODE.read_text());isolated=mode['isolated'];selected=budget(isolated)
        capacity=self.max_num_scheduled_tokens
        self.max_num_scheduled_tokens=selected
        try:
            output=ISOLATED_SCHEDULE(self,throttle_prefills) if isolated else Scheduler.schedule(self,throttle_prefills)
        finally:self.max_num_scheduled_tokens=capacity
        if isolated:rotate_after_scheduled(self.running,output.num_scheduled_tokens)
        if output.total_num_scheduled_tokens>selected:raise ValueError('Native token budget exceeded')
        with STEPS.open('a') as stream:
            stream.write(json.dumps(dict(monotonic_ns=time.monotonic_ns(),phase=mode['phase'],isolated=isolated,
                scheduled=dict(output.num_scheduled_tokens),total_tokens=output.total_num_scheduled_tokens,
                token_budget=selected,running=len(self.running),waiting=len(self.waiting),pipeline_batches=self.vllm_config.max_concurrent_batches))+'\n')
        return output
