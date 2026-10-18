"""Event-only stage boundaries, with no host timestamps or event queries."""
import inspect
from types import SimpleNamespace

import small_sft_head_pair_stage_timing as staged
from small_sft_head_pair_stage_timing import Original, Wait


class Timer:
    def __init__(self, torch):
        self.events = [(torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True)) for _ in range(14)]
        for pair in self.events:
            for event in pair:
                event.record()
        self.slot = 0

    def call(self, label, function, *args):
        begin, end = self.events[self.slot]
        self.slot = (self.slot+1) % len(self.events)
        begin.record()
        result = function(*args)
        end.record()
        return result


exec(compile(inspect.getsource(staged.HeadPair), __file__+':event_only', 'exec'), globals())
