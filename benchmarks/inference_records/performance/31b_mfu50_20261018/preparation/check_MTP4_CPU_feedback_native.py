"""Installed native draft-update/abort consumer and CPU three-message ordering."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import inspect
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from vllm.v1.worker.gpu import pp_utils
from inference_31b_mtp4_cpu_feedback import MTP4CPUFeedbackHandler as Handler, PPHandler, model_runner


def run():
    assert model_runner.PPHandler is Handler
    cases=[]
    for freed,needed in (([0,0],[True,True]),([1,1],[True,True]),([1,0],[True,True]),([0,0],[False,True])):
        events=[]
        class Event:
            def record(self,stream):events.append('record')
            def synchronize(self):events.append('DMA_complete')
        class Work:
            def __init__(self,name):self.name=name
            def wait(self):events.append('wait_'+self.name)
        h=Handler.__new__(Handler)
        h.device=torch.device('cpu');h.broadcast_stream=SimpleNamespace(synchronize=lambda:None)
        def wait_event(event):
            assert events[-1]=='DMA_complete';events.append('native_wait')
        h.main_stream=SimpleNamespace(wait_event=wait_event)
        h.req_idx_gen_np=np.array(freed,dtype=np.int32)
        h.feedback_counts=dict(cpu_consumed=0,cpu_drafts_consumed=0)
        tokens=torch.empty((2,5),dtype=torch.int64);combined=torch.empty((2,2),dtype=torch.int32)
        drafts=torch.empty((2,4),dtype=torch.int64)
        slot=pp_utils.PendingRecv(Event(),tokens,*combined.unbind(0),torch.tensor([0,1]),np.array([0,1]),np.array(needed),np.array([0,0],dtype=np.int32),drafts)
        host_tokens=torch.tensor([[11,12,13,14,15],[21,22,23,24,25]])
        host_counts=torch.tensor([[5,3],[0,2]],dtype=torch.int32)
        host_drafts=torch.tensor([[31,32,33,34],[41,42,43,44]])
        works=[Work('tokens'),Work('counts'),Work('drafts')]
        h.cpu_pending={id(slot):(works,host_tokens,host_counts,combined)}
        h.cpu_draft_pending={id(slot):(host_drafts,works[-1])}
        h.queue=deque([slot]+[None]*5)
        destination=torch.full((2,4),-1,dtype=torch.int64)
        with patch.object(torch.cuda,'stream',lambda stream:nullcontext()),patch.object(pp_utils,'async_tensor_h2d',lambda data,**kw:torch.as_tensor(data)):
            output=h.get_prev_sampled_outputs(destination)
        assert events[:6]==['wait_drafts','wait_tokens','wait_counts','wait_drafts','record','DMA_complete']
        assert torch.equal(tokens,host_tokens) and torch.equal(combined,host_counts) and torch.equal(drafts,host_drafts)
        assert not h.cpu_pending and not h.cpu_draft_pending and len(h.queue)==6 and h.queue[-1] is None
        excluded=np.array(freed,dtype=bool)|~np.array(needed)
        for i in range(2): assert torch.equal(destination[i],torch.full((4,),-1) if excluded[i] else host_drafts[i])
        if excluded.all():assert output is None
        else:assert output['idx_mapping'].tolist()==np.where(excluded,-1,[0,1]).tolist()
        cases.append(dict(freed=freed,needed=needed,all_three_buffers_exact=True,native_draft_update_exact=True))
    # The RPC must drain inference tensors outside the model inference context.
    with torch.inference_mode():
        tokens=torch.empty((2,5),dtype=torch.int64);combined=torch.empty((2,2),dtype=torch.int32);drafts=torch.empty((2,4),dtype=torch.int64)
    slot=pp_utils.PendingRecv(Event(),tokens,*combined.unbind(0),torch.tensor([0,1]),np.array([0,1]),np.array([True,True]),np.array([0,0],dtype=np.int32),drafts)
    h.queue=deque([slot]+[None]*5);h.cpu_sends=[]
    h.cpu_pending={id(slot):(works,host_tokens,host_counts,combined)};h.cpu_draft_pending={id(slot):(host_drafts,works[-1])}
    with patch.object(torch.cuda,'stream',lambda stream:nullcontext()):changed=h.set_cpu_feedback(False)
    assert not changed['pending_cpu_receives'] and not h.cpu_draft_pending and torch.equal(drafts,host_drafts)
    # A failed draft receive must publish no CUDA event and retain its buffers.
    events=[]
    class Failed:
        def wait(self):raise RuntimeError('draft receive failed')
    bad=Failed();h.cpu_pending={id(slot):([bad],host_tokens,host_counts,combined)};h.cpu_draft_pending={id(slot):(host_drafts,bad)}
    try:h._finish_slot(slot)
    except RuntimeError:pass
    else:raise AssertionError('Hidden third-message receive failure')
    assert not events and id(slot) in h.cpu_pending and id(slot) in h.cpu_draft_pending
    # The actual two-message and third-message CPU methods share one FIFO.
    events=[]
    class Ready:
        def synchronize(self):events.append('D2H_complete')
    class Sent:
        def wait(self):events.append('send_wait')
    def broadcast(tensor,**kwargs):
        assert kwargs==dict(src=5,group='CPU',async_op=True)
        events.append('tokens' if tensor is host_tokens else 'counts' if tensor is host_counts else 'drafts')
        return Sent()
    h.last_rank,h.cpu_feedback_group=5,'CPU'
    with patch.object(torch.distributed,'broadcast',broadcast),ThreadPoolExecutor(max_workers=1) as sender:
        a=sender.submit(h._send_ready,Ready(),host_tokens,host_counts)
        b=sender.submit(h._send_drafts_ready,Ready(),host_drafts)
        a.result();b.result()
    assert events==['D2H_complete','tokens','counts','send_wait','send_wait','D2H_complete','drafts','send_wait']
    assert not torch.cuda.is_initialized()
    return dict(CPU_only=True,GPU_devices=0,model_startups=0,native_consumer_cases=cases,
        third_message_failure_propagates=True,three_message_FIFO_and_D2H_order_passed=True,
        mode_change_drains_all_three_inference_tensors=True,
        native_consumer_sha256=hashlib.sha256(inspect.getsource(PPHandler.get_prev_sampled_outputs).encode()).hexdigest(),
        scope='Actual native consumer and CPU handler methods with CPU buffers/fake CUDA events and fake CPU collectives. No real distributed/GPU protocol, model arithmetic, quality or speed claim.')


if __name__=='__main__':print(json.dumps(run()))
