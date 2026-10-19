"""Exercise the installed native abort/slot consumer on CPU; no model startup."""
from collections import deque
from contextlib import nullcontext
import hashlib
import inspect
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from vllm.v1.worker import worker_base
from vllm.v1.worker.gpu import pp_utils
from inference_31b_cpu_feedback import CPUFeedbackHandler, PPHandler, model_runner


def run():
    assert model_runner.PPHandler is CPUFeedbackHandler
    source = inspect.getsource(worker_base.WorkerWrapperBase.init_worker)
    assert source.index('worker_extension_cls = resolve_obj_by_qualname') < source.index('self.worker = worker_class')
    original = inspect.getsource(PPHandler.get_prev_sampled_outputs)
    cases = []
    for freed, needed in (([0, 0], [True, True]), ([1, 1], [True, True]),
                           ([1, 0], [True, True]), ([0, 0], [False, True])):
        events = []
        class Event:
            def record(self, stream): events.append('record')
            def synchronize(self): events.append('DMA_complete')
        class Work:
            def wait(self): events.append('CPU_wait')
        def wait_event(event):
            assert events[-1] == 'DMA_complete'
            events.append('native_wait')
        h = CPUFeedbackHandler.__new__(CPUFeedbackHandler)
        h.broadcast_stream = object()
        h.main_stream = SimpleNamespace(wait_event=wait_event)
        h.req_idx_gen_np = np.array(freed, dtype=np.int32)
        h.device = torch.device('cpu')
        h.feedback_counts = dict(cpu_consumed=0)
        tokens, combined = torch.empty((2, 1), dtype=torch.int64), torch.empty((2, 2), dtype=torch.int32)
        slot = pp_utils.PendingRecv(Event(), tokens, *combined.unbind(0), torch.tensor([0, 1]),
            np.array([0, 1]), np.array(needed), np.array([0, 0], dtype=np.int32))
        h.queue = deque([slot] + [None]*5)
        host_tokens = torch.tensor([[123], [456]], dtype=torch.int64)
        host_combined = torch.tensor([[1, 1], [0, 0]], dtype=torch.int32)
        h.cpu_pending = {id(slot): ([Work(), Work()], host_tokens, host_combined, combined)}
        with patch.object(torch.cuda, 'stream', lambda stream: nullcontext()), \
             patch.object(pp_utils, 'async_tensor_h2d', lambda data, **kw: torch.as_tensor(data)):
            output = h.get_prev_sampled_outputs()
        assert events[:4] == ['CPU_wait', 'CPU_wait', 'record', 'DMA_complete']
        assert len(h.queue) == 6 and h.queue[-1] is None and not h.cpu_pending
        assert torch.equal(tokens, host_tokens) and torch.equal(combined, host_combined)
        excluded = np.array(freed, dtype=bool) | ~np.array(needed)
        if excluded.all():
            assert output is None and events[-1] == 'DMA_complete'
        else:
            assert events[-1] == 'native_wait'
            assert output['idx_mapping'].tolist() == np.where(excluded, -1, [0, 1]).tolist()
        cases.append(dict(freed=freed, needed=needed, native_abort_filter_and_queue_preserved=True))
    # A failed CPU receive must never publish a CUDA-ready event or discard the
    # pending receive as if it succeeded.
    events = []
    class FailedWork:
        def wait(self): raise RuntimeError('receive failed')
    h.cpu_pending = {id(slot): ([FailedWork()], host_tokens, host_combined, combined)}
    with patch.object(torch.cuda, 'stream', lambda stream: nullcontext()):
        try: h._finish_slot(slot)
        except RuntimeError: pass
        else: raise AssertionError('Failed receive was hidden')
    assert not events and id(slot) in h.cpu_pending
    # The collective RPC runs outside the model's inference-mode context. Its
    # drain must still update the inference tensors allocated by receive().
    events = []
    with torch.inference_mode():
        tokens = torch.empty((2, 1), dtype=torch.int64)
        combined = torch.empty((2, 2), dtype=torch.int32)
        slot = pp_utils.PendingRecv(Event(), tokens, *combined.unbind(0), torch.tensor([0, 1]),
            np.array([0, 1]), np.array([True, True]), np.array([0, 0], dtype=np.int32))
    assert tokens.is_inference() and not torch.is_inference_mode_enabled()
    h.queue = deque([slot] + [None]*5)
    h.cpu_pending = {id(slot): ([Work(), Work()], host_tokens, host_combined, combined)}
    h.cpu_sends = []
    h.broadcast_stream = SimpleNamespace(synchronize=lambda: events.append('stream_drained'))
    with patch.object(torch.cuda, 'stream', lambda stream: nullcontext()):
        switched = h.set_cpu_feedback(False)
    assert switched['pending_cpu_receives'] == 0 and not switched['enabled']
    assert torch.equal(tokens, host_tokens) and torch.equal(combined, host_combined)
    assert events == ['CPU_wait', 'CPU_wait', 'record', 'DMA_complete', 'stream_drained']
    # Producer sends only after D2H completion, in native token/count order.
    events = []
    class Ready:
        def synchronize(self): events.append('D2H_complete')
    class Sent:
        def wait(self): events.append('send_wait')
    def broadcast(tensor, **kwargs):
        assert kwargs == dict(src=5, group='dedicated', async_op=True)
        events.append('tokens' if tensor is host_tokens else 'counts')
        return Sent()
    h.last_rank, h.cpu_feedback_group = 5, 'dedicated'
    with patch.object(torch.distributed, 'broadcast', broadcast):
        h._send_ready(Ready(), host_tokens, host_combined)
    assert events == ['D2H_complete', 'tokens', 'counts', 'send_wait', 'send_wait']
    return dict(CPU_only=True, GPU_devices=0, model_startups=0, native_consumer_cases=cases,
        receive_failure_propagates=True, producer_dependency_order_passed=True,
        mode_change_drains_inference_tensors_outside_model_context=True,
        extension_resolved_before_worker_constructor=True,
        native_consumer_sha256=hashlib.sha256(original.encode()).hexdigest())


if __name__ == '__main__':
    print(json.dumps(run()))
