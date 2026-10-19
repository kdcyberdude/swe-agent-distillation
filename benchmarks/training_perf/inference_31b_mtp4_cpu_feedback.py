"""Extend the screened CPU PP feedback with the native four-token draft message."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import torch
from vllm.distributed.parallel_state import get_pp_group

from inference_31b_cpu_feedback import CPUFeedbackHandler, PPHandler, compute_need_sampled_mask, model_runner
from inference_31b_mtp4_worker import FourDraftWorkerExtension


class MTP4CPUFeedbackHandler(CPUFeedbackHandler):
    def __init__(self, max_num_reqs, num_speculative_steps, device):
        group = get_pp_group()
        if group.world_size != 6 or max_num_reqs != 6 or num_speculative_steps != 4:
            raise ValueError('Require original PP6/maxseq6/four-draft feedback')
        PPHandler.__init__(self, max_num_reqs, num_speculative_steps, device)
        self.cpu_feedback_group = torch.distributed.new_group(
            ranks=group.ranks, backend='gloo', timeout=timedelta(seconds=30))
        self.cpu_feedback_enabled = False
        self.cpu_pending, self.cpu_draft_pending = {}, {}
        self.cpu_sends = []
        self.cpu_sender = ThreadPoolExecutor(max_workers=1) if self.is_last_rank else None
        self.feedback_counts = dict(cpu_sent=0, cpu_received=0, cpu_consumed=0,
            native_sent=0, native_received=0, cpu_drafts_sent=0,
            cpu_drafts_received=0, cpu_drafts_consumed=0, native_drafts_sent=0)

    def receive(self, input_batch):
        result = super().receive(input_batch)
        if not self.cpu_feedback_enabled:
            return result
        slot = self.queue[-1]
        if slot is None:
            return result
        assert id(slot) in self.cpu_pending and slot.draft_tokens is None
        host = torch.empty((input_batch.num_reqs, 4), dtype=torch.int64, pin_memory=True)
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            drafts = torch.empty_like(host, device=self.device, pin_memory=False)
            drafts.record_stream(self.main_stream)
        work = torch.distributed.broadcast(host, src=self.last_rank,
            group=self.cpu_feedback_group, async_op=True)
        self.cpu_pending[id(slot)][0].append(work)
        self.cpu_draft_pending[id(slot)] = (host, work)
        slot.draft_tokens = drafts
        self.feedback_counts['cpu_drafts_received'] += 1
        return result

    def _finish_slot(self, slot):
        pending = self.cpu_draft_pending.get(id(slot))
        if pending is not None:
            host, work = pending
            work.wait()
            with torch.cuda.stream(self.broadcast_stream):
                slot.draft_tokens.copy_(host, non_blocking=True)
        # The existing event is recorded after all three H2D copies. Its
        # synchronization keeps the additional pinned draft buffer alive too.
        super()._finish_slot(slot)
        if pending is not None:
            del self.cpu_draft_pending[id(slot)]
            self.feedback_counts['cpu_drafts_consumed'] += 1

    def _send_drafts_ready(self, ready, host):
        ready.synchronize()
        torch.distributed.broadcast(host, src=self.last_rank,
            group=self.cpu_feedback_group, async_op=True).wait()

    def broadcast_drafts(self, draft_tokens, input_batch):
        if not self.cpu_feedback_enabled:
            self.feedback_counts['native_drafts_sent'] += int(compute_need_sampled_mask(input_batch) is not None)
            return PPHandler.broadcast_drafts(self, draft_tokens, input_batch)
        assert self.is_last_rank
        if compute_need_sampled_mask(input_batch) is None:
            return
        while self.cpu_sends and self.cpu_sends[0].done():
            self.cpu_sends.pop(0).result()
        if len(self.cpu_sends) >= 7:
            self.cpu_sends.pop(0).result(timeout=35)
        host = torch.empty((input_batch.num_reqs, 4), dtype=torch.int64, pin_memory=True)
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            send = draft_tokens[input_batch.idx_mapping].contiguous()
            assert send.shape == host.shape and send.dtype == host.dtype
            host.copy_(send, non_blocking=True)
            ready = self.broadcast_stream.record_event()
            draft_tokens.record_stream(self.broadcast_stream)
            input_batch.idx_mapping.record_stream(self.broadcast_stream)
        # The inherited sample/count send and this draft send share one FIFO.
        self.cpu_sends.append(self.cpu_sender.submit(self._send_drafts_ready, ready, host))
        self.feedback_counts['cpu_drafts_sent'] += 1


if model_runner.PPHandler is not CPUFeedbackHandler:
    raise ValueError('Unexpected feedback factory before the MTP4 adapter')
model_runner.PPHandler = MTP4CPUFeedbackHandler


class MTP4CPUFeedbackWitness(FourDraftWorkerExtension):
    def gemma31b_feedback_mode(self, enabled):
        handler = self.model_runner.pp_handler
        if type(handler) is not MTP4CPUFeedbackHandler:
            raise ValueError('The private MTP4 feedback factory was not used')
        result = handler.set_cpu_feedback(enabled)
        assert not handler.cpu_draft_pending
        return dict(rank=self.rank, handler=type(handler).__name__, **result)
