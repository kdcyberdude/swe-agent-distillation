"""Fourteen request slots for the unchanged three-message CPU feedback."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import torch
from vllm.distributed.parallel_state import get_pp_group
from inference_31b_partial_prefill_worker import PartialPrefillCPUFeedbackWitness
from inference_31b_mtp4_lanes12_cpu_feedback import TwelveLaneCPUFeedbackHandler
import inference_31b_mtp4_cpu_feedback as screened


class FourteenLaneCPUFeedbackHandler(screened.MTP4CPUFeedbackHandler):
    def __init__(self,max_num_reqs,num_speculative_steps,device):
        group=get_pp_group()
        if group.world_size!=6 or max_num_reqs!=14 or num_speculative_steps!=4:
            raise ValueError('Require PP6/maxseq14/four-draft feedback')
        screened.PPHandler.__init__(self,max_num_reqs,num_speculative_steps,device)
        self.cpu_feedback_group=torch.distributed.new_group(
            ranks=group.ranks,backend='gloo',timeout=timedelta(seconds=30))
        self.cpu_feedback_enabled=False
        self.cpu_pending,self.cpu_draft_pending={},{}
        self.cpu_sends=[]
        self.cpu_sender=ThreadPoolExecutor(max_workers=1) if self.is_last_rank else None
        self.feedback_counts=dict(cpu_sent=0,cpu_received=0,cpu_consumed=0,
            native_sent=0,native_received=0,cpu_drafts_sent=0,
            cpu_drafts_received=0,cpu_drafts_consumed=0,native_drafts_sent=0)


assert screened.model_runner.PPHandler is TwelveLaneCPUFeedbackHandler
screened.model_runner.PPHandler=FourteenLaneCPUFeedbackHandler


class FourteenCPUFeedbackWitness(PartialPrefillCPUFeedbackWitness):
    def gemma31b_feedback_mode(self,enabled):
        handler=self.model_runner.pp_handler
        assert type(handler) is FourteenLaneCPUFeedbackHandler
        result=handler.set_cpu_feedback(enabled)
        assert not handler.cpu_draft_pending
        return dict(rank=self.rank,handler=type(handler).__name__,**result)
