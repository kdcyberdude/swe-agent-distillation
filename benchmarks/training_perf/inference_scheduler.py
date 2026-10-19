"""Change token admission only; preserve native sync/async scheduling machinery."""
import json
import os
from pathlib import Path

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler


class _PrefillBudget:
    def schedule(self, *args, **kwargs):
        original = self.max_num_scheduled_tokens
        queues = (self.running, self.waiting, self.skipped_waiting)
        long_prompt = any(r.num_prompt_tokens >= 8192 for queue in queues for r in queue)
        budget = original if long_prompt else min(original, 512)
        self.max_num_scheduled_tokens = budget
        try:
            result = super().schedule(*args, **kwargs)
            total = sum(result.num_scheduled_tokens.values())
            if total > budget:
                raise ValueError("Native schedule exceeded its declared admission budget")
            recorded = getattr(self, "_audited_budgets", set())
            path = os.environ.get("GEMMA_PREFILL_SCHEDULER_AUDIT")
            if path and total and budget not in recorded:
                with Path(path).open("a") as output:
                    output.write(json.dumps({"native_scheduler": type(self).__mro__[2].__name__,
                        "native_budget": original, "admission_budget": budget,
                        "scheduled_tokens": total, "has_long_prompt": long_prompt}) + "\n")
                self._audited_budgets = recorded | {budget}
            return result
        finally:
            self.max_num_scheduled_tokens = original


class AdaptiveAsyncScheduler(_PrefillBudget, AsyncScheduler):
    pass


class AdaptiveSyncScheduler(_PrefillBudget, Scheduler):
    pass


class AdaptivePrefillScheduler:
    def __new__(cls, vllm_config, *args, **kwargs):
        scheduler = (AdaptiveAsyncScheduler if vllm_config.scheduler_config.async_scheduling
                     else AdaptiveSyncScheduler)
        return scheduler(vllm_config, *args, **kwargs)
