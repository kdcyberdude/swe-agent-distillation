"""Private PP6 sampled-token transport; native slot cadence and postprocess stay."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import torch
from vllm.distributed.parallel_state import get_pp_group
from vllm.v1.worker.gpu.pp_utils import PPHandler, PendingRecv, compute_need_sampled_mask

from inference_31b_cast_policy_witness import CastPolicyWitness


class CPUFeedbackHandler(PPHandler):
    def __init__(self, max_num_reqs, num_speculative_steps, device):
        group = get_pp_group()
        if group.world_size != 6 or max_num_reqs != 6 or num_speculative_steps:
            raise ValueError('Only unchanged PP6/maxseq6 without speculation is supported')
        super().__init__(max_num_reqs, num_speculative_steps, device)
        self.cpu_feedback_group = torch.distributed.new_group(
            ranks=group.ranks, backend='gloo', timeout=timedelta(seconds=30))
        self.cpu_feedback_enabled = False
        self.cpu_pending = {}
        self.cpu_sends = []
        self.cpu_sender = ThreadPoolExecutor(max_workers=1) if self.is_last_rank else None
        self.feedback_counts = dict(cpu_sent=0, cpu_received=0, cpu_consumed=0,
                                    native_sent=0, native_received=0)

    def _finish_slot(self, slot):
        pending = self.cpu_pending.get(id(slot))
        if pending is None:
            return
        works, host_tokens, host_combined, combined = pending
        for work in works:
            work.wait()
        # Record the CUDA event only AFTER the CPU receives and H2D copies have
        # been enqueued. Waiting on an unrecorded CUDA event would not protect data.
        with torch.cuda.stream(self.broadcast_stream):
            slot.sampled_tokens.copy_(host_tokens, non_blocking=True)
            combined.copy_(host_combined, non_blocking=True)
            slot.event.record(self.broadcast_stream)
        # Host buffers must outlive asynchronous DMA, including aborted requests.
        slot.event.synchronize()
        del self.cpu_pending[id(slot)]
        self.feedback_counts['cpu_consumed'] += 1

    def get_prev_sampled_outputs(self, draft_tokens_to_update=None):
        if self.queue and self.queue[0] is not None:
            self._finish_slot(self.queue[0])
        # Native generation counters, abort filtering, queue rotation and CUDA
        # dependency remain in the installed method.
        return super().get_prev_sampled_outputs(draft_tokens_to_update)

    @torch.inference_mode()
    def set_cpu_feedback(self, enabled):
        if type(enabled) is not bool:
            raise ValueError('An explicit transport selector is required')
        for slot in self.queue:
            if slot is not None:
                self._finish_slot(slot)
        for future in self.cpu_sends:
            future.result(timeout=35)
        self.cpu_sends.clear()
        self.broadcast_stream.synchronize()
        self.cpu_feedback_enabled = enabled
        return dict(enabled=enabled, counts=dict(self.feedback_counts),
                    pending_cpu_receives=len(self.cpu_pending),
                    native_queue_slots=len(self.queue))

    def receive(self, input_batch):
        if not self.cpu_feedback_enabled:
            self.feedback_counts['native_received'] += int(compute_need_sampled_mask(input_batch) is not None)
            return super().receive(input_batch)
        assert not self.is_last_rank
        mask = compute_need_sampled_mask(input_batch)
        if mask is None:
            return False
        n = input_batch.num_reqs
        host_tokens = torch.empty((n, self.max_sample_len), dtype=torch.int64, pin_memory=True)
        host_combined = torch.empty((2, n), dtype=torch.int32, pin_memory=True)
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            tokens = torch.empty_like(host_tokens, device=self.device, pin_memory=False)
            combined = torch.empty_like(host_combined, device=self.device, pin_memory=False)
            tokens.record_stream(self.main_stream)
            combined.record_stream(self.main_stream)
        # Only CPU collectives are posted before the peer samples. No GPU kernel
        # occupies an SM while this pending feedback waits for the last stage.
        works = [torch.distributed.broadcast(t, src=self.last_rank,
                 group=self.cpu_feedback_group, async_op=True)
                 for t in (host_tokens, host_combined)]
        slot = PendingRecv(torch.cuda.Event(), tokens, *combined.unbind(0),
                           input_batch.idx_mapping, input_batch.idx_mapping_np,
                           mask, self.req_idx_gen_np[input_batch.idx_mapping_np])
        self.cpu_pending[id(slot)] = (works, host_tokens, host_combined, combined)
        self.queue[-1] = slot
        self.feedback_counts['cpu_received'] += 1
        return bool(mask.all())

    def _send_ready(self, ready, host_tokens, host_combined):
        ready.synchronize()
        works = [torch.distributed.broadcast(t, src=self.last_rank,
                 group=self.cpu_feedback_group, async_op=True)
                 for t in (host_tokens, host_combined)]
        for work in works:
            work.wait()

    def broadcast(self, sampled_token_ids, num_sampled, num_rejected, input_batch):
        if not self.cpu_feedback_enabled:
            self.feedback_counts['native_sent'] += int(compute_need_sampled_mask(input_batch) is not None)
            return super().broadcast(sampled_token_ids, num_sampled, num_rejected, input_batch)
        assert self.is_last_rank and sampled_token_ids.dtype == torch.int64
        if compute_need_sampled_mask(input_batch) is None:
            return
        # Surface prior send errors and keep the single FIFO sender bounded by
        # the original seven in-flight model slots.
        while self.cpu_sends and self.cpu_sends[0].done():
            self.cpu_sends.pop(0).result()
        if len(self.cpu_sends) >= 7:
            self.cpu_sends.pop(0).result(timeout=35)
        host_tokens = torch.empty((input_batch.num_reqs, self.max_sample_len),
                                  dtype=torch.int64, pin_memory=True)
        host_combined = torch.empty((2, input_batch.num_reqs), dtype=torch.int32, pin_memory=True)
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            tokens = torch.nn.functional.pad(sampled_token_ids,
                        (0, self.max_sample_len - sampled_token_ids.shape[-1]))
            combined = torch.stack((num_sampled, num_rejected), dim=0)
            host_tokens.copy_(tokens, non_blocking=True)
            host_combined.copy_(combined, non_blocking=True)
            ready = self.broadcast_stream.record_event()
            for tensor in (sampled_token_ids, num_sampled, num_rejected):
                tensor.record_stream(self.broadcast_stream)
        self.cpu_sends.append(self.cpu_sender.submit(self._send_ready, ready, host_tokens, host_combined))
        self.feedback_counts['cpu_sent'] += 1


# The extension is resolved before Worker construction. Replace only this
# private process's factory reference; keep the installed PPHandler untouched.
from vllm.v1.worker.gpu import model_runner

if model_runner.PPHandler is not PPHandler:
    raise ValueError('An unexpected PP handler factory is already installed')
model_runner.PPHandler = CPUFeedbackHandler


class CPUFeedbackWitness(CastPolicyWitness):
    def gemma31b_feedback_mode(self, enabled):
        handler = self.model_runner.pp_handler
        if type(handler) is not CPUFeedbackHandler:
            raise ValueError('The private feedback factory was not used')
        return dict(rank=self.rank, handler=type(handler).__name__,
                    **handler.set_cpu_feedback(enabled))
