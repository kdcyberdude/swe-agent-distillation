"""Observe the original prefill-first scheduler and its untouched native callbacks."""
import json
from pathlib import Path
import time

from inference_31b_prefill_first_pairs import PrefillFirstDecodePairsScheduler
from inference_31b_mtp4_decode_pairs import MODE
from inference_31b_step_progress import StepProgress

EVENTS=Path('/kaggle/working/mfu_step_progress.jsonl')


class ProgressObservedScheduler(PrefillFirstDecodePairsScheduler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._mfu_progress=StepProgress(EVENTS)

    def schedule(self,throttle_prefills=False):
        phase=json.loads(MODE.read_text())['phase'];begin=time.monotonic_ns()
        result=super().schedule(throttle_prefills);end=time.monotonic_ns()
        self._mfu_progress.scheduled(result,self.requests,begin_ns=begin,end_ns=end,
            step=self.current_step,phase=phase)
        return result

    def update_from_output(self,scheduler_output,model_runner_output):
        context=self._mfu_progress.before_update(scheduler_output,self.requests)
        begin=time.monotonic_ns()
        result=super().update_from_output(scheduler_output,model_runner_output)
        self._mfu_progress.completed(context,begin_ns=begin,end_ns=time.monotonic_ns())
        return result
