"""Twelve-slot constructor for the screened native MTP4 three-message transport."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import hashlib
from pathlib import Path

import torch
from vllm.distributed.parallel_state import get_pp_group

import inference_31b_mtp4_cpu_feedback as screened
from inference_31b_mtp4_lanes12 import TwelveLaneWitness

if hashlib.sha256(Path(screened.__file__).read_bytes()).hexdigest() != '7f3a71877a82804d4198cb2fbdebb6166a8e9b87e0dff59ec831b44c2fffcef9':
    raise ValueError('The screened four-draft transport source changed')


class TwelveLaneCPUFeedbackHandler(screened.MTP4CPUFeedbackHandler):
    def __init__(self, max_num_reqs, num_speculative_steps, device):
        group = get_pp_group()
        if group.world_size != 6 or max_num_reqs != 12 or num_speculative_steps != 4:
            raise ValueError('Require PP6/maxseq12/four-draft feedback')
        screened.PPHandler.__init__(self, max_num_reqs, num_speculative_steps, device)
        self.cpu_feedback_group = torch.distributed.new_group(
            ranks=group.ranks, backend='gloo', timeout=timedelta(seconds=30))
        self.cpu_feedback_enabled = False
        self.cpu_pending, self.cpu_draft_pending = {}, {}
        self.cpu_sends = []
        self.cpu_sender = ThreadPoolExecutor(max_workers=1) if self.is_last_rank else None
        self.feedback_counts = dict(cpu_sent=0, cpu_received=0, cpu_consumed=0,
            native_sent=0, native_received=0, cpu_drafts_sent=0,
            cpu_drafts_received=0, cpu_drafts_consumed=0, native_drafts_sent=0)


if screened.model_runner.PPHandler is not screened.MTP4CPUFeedbackHandler:
    raise ValueError('Unexpected feedback factory before the twelve-slot adapter')
screened.model_runner.PPHandler = TwelveLaneCPUFeedbackHandler


class TwelveLaneCPUFeedbackWitness(TwelveLaneWitness):
    def gemma31b_feedback_mode(self, enabled):
        handler = self.model_runner.pp_handler
        if type(handler) is not TwelveLaneCPUFeedbackHandler:
            raise ValueError('The private twelve-slot MTP4 feedback factory was not used')
        result = handler.set_cpu_feedback(enabled)
        assert not handler.cpu_draft_pending
        return dict(rank=self.rank, handler=type(handler).__name__, **result)
