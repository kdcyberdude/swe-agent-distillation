"""Host timestamps around the tested stage wrappers, without CUDA markers."""
import inspect
import time
from types import SimpleNamespace

import small_sft_head_pair_stage_timing as staged
from small_sft_head_pair_stage_timing import Original, Wait


class Timer:
    def __init__(self, torch):
        self.anchor = None

    def start_sample(self, anchor, case, sample):
        self.anchor, self.case, self.sample = anchor, case, sample
        self.calls = []

    def call(self, label, function, *args):
        if self.anchor is None:
            return function(*args)
        started = time.monotonic_ns()
        result = function(*args)
        self.calls.append(dict(label=label, host_ns=[started, time.monotonic_ns()]))
        return result

    def finish_sample(self):
        self.anchor = None
        return dict(case=self.case, sample=self.sample, stages=self.calls)


# Keep every provider/request/wait wrapper identical to the tested event probe.
exec(compile(inspect.getsource(staged.HeadPair), __file__+':host_only', 'exec'), globals())
