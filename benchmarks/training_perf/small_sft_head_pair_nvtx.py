"""CPU NVTX scopes around the existing paired providers, requests and waits."""
import inspect
from types import SimpleNamespace

import small_sft_head_pair_stage_timing as staged
from small_sft_head_pair_stage_timing import Original, Wait


class Timer:
    def __init__(self, torch):
        self.nvtx = torch.cuda.nvtx

    def call(self, label, function, *args):
        self.nvtx.range_push(label)
        try:
            return function(*args)
        finally:
            self.nvtx.range_pop()


exec(compile(inspect.getsource(staged.HeadPair), __file__+':nvtx', 'exec'), globals())
