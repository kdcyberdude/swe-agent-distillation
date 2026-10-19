"""Observe unchanged native1K PP6 scheduler/model-result completion boundaries."""
import json
import time

from inference_31b_prefill_budget import BudgetScheduler, MODE
from inference_adk_prefill_completion import PrefillCompletion


class CompletionBudgetScheduler(BudgetScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prefill_completion = PrefillCompletion()
        self.completion_path = MODE.parent/'completed_model_steps.jsonl'

    def schedule(self, throttle_prefills=False):
        before = time.monotonic_ns()
        output = super().schedule(throttle_prefills)
        phase = json.loads(MODE.read_text())['phase']
        self.prefill_completion.scheduled(output, before, phase)
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        # Native EngineCore has awaited the actual model future before this call.
        ready = time.monotonic_ns()
        result = super().update_from_output(scheduler_output, model_runner_output)
        row = self.prefill_completion.completed(scheduler_output, ready)
        if row is not None:
            with self.completion_path.open('a') as stream:
                stream.write(json.dumps(row)+'\n')
        return result
