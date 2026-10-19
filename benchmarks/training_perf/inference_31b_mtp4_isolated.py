"""Reuse the guarded native singleton admission for four-draft PP6 scheduling."""
import json
import time

from inference_31b_mtp_history_budget import HistoryBudgetScheduler, schedule_1K
from inference_31b_request_pipeline import ISOLATED_SCHEDULE, MODE, STEPS, rotate_after_scheduled
from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class IsolatedMTP4Scheduler(HistoryBudgetScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        spec = self.vllm_config.speculative_config
        if spec is None or spec.method != 'mtp' or spec.num_speculative_tokens != 4:
            raise ValueError('Require native four-draft MTP with the original PP6 budget contract')

    def schedule(self, throttle_prefills=False):
        mode = json.loads(MODE.read_text())
        isolated = mode['isolated']
        if type(isolated) is not bool or mode.get('token_budget', 1024) != 1024:
            raise ValueError('Require an explicit singleton selector and the original1K budget')
        output = schedule_1K(self, lambda: ISOLATED_SCHEDULE(self, throttle_prefills) if isolated else
            AsyncScheduler.schedule(self, throttle_prefills))
        if isolated: rotate_after_scheduled(self.running, output.num_scheduled_tokens)
        with STEPS.open('a') as stream:
            stream.write(json.dumps(dict(monotonic_ns=time.monotonic_ns(), phase=mode['phase'],
                isolated=isolated, speculative=True, scheduled=dict(output.num_scheduled_tokens),
                total_tokens=output.total_num_scheduled_tokens, running=len(self.running), waiting=len(self.waiting),
                pipeline_batches=self.vllm_config.max_concurrent_batches, token_budget=1024))+'\n')
        return output
