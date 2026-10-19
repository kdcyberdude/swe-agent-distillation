"""Same native async scheduling and effective1K budget with or without MTP."""
import json
from pathlib import Path
import time

from vllm.v1.core.sched.async_scheduler import AsyncScheduler

MODE=Path('/kaggle/working/request_pipeline_mode.json')
STEPS=Path('/kaggle/working/mtp_history_steps.jsonl')


def schedule_1K(scheduler,native):
    saved=scheduler.max_num_scheduled_tokens
    if saved!=2048:raise ValueError('Preserve the original2048 engine capacity')
    scheduler.max_num_scheduled_tokens=1024
    try:output=native()
    finally:scheduler.max_num_scheduled_tokens=saved
    if output.total_num_scheduled_tokens>1024:raise ValueError('Effective native budget exceeded1024')
    return output


class HistoryBudgetScheduler(AsyncScheduler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if ((self.parallel_config.tensor_parallel_size,self.parallel_config.pipeline_parallel_size,self.parallel_config.data_parallel_size)!=(1,6,1)
                or not self.scheduler_config.async_scheduling or self.max_num_running_reqs!=6
                or self.max_num_scheduled_tokens!=2048 or self.cache_config.enable_prefix_caching
                or self.max_model_len!=32768 or not self.vllm_config.use_v2_model_runner
                or self.vllm_config.max_concurrent_batches!=7):
            raise ValueError('Require original native TP1PP6DP1/async/maxseq6/2048/APCoff/32K/V2/seven slots')

    def schedule(self,throttle_prefills=False):
        output=schedule_1K(self,lambda:super(HistoryBudgetScheduler,self).schedule(throttle_prefills))
        with STEPS.open('a') as stream:
            stream.write(json.dumps(dict(monotonic_ns=time.monotonic_ns(),phase=json.loads(MODE.read_text())['phase'],
                scheduled=dict(output.num_scheduled_tokens),total_tokens=output.total_num_scheduled_tokens,
                token_budget=1024,engine_capacity=self.max_num_scheduled_tokens,
                speculative=self.vllm_config.speculative_config is not None,
                pipeline_batches=self.vllm_config.max_concurrent_batches))+'\n')
        return output
