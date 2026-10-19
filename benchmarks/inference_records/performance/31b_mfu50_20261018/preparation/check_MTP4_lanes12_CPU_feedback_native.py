"""Installed CPU-only constructor, twelve-slot native abort/draft mapping and FIFO."""
from collections import deque
from contextlib import nullcontext
import ast
import hashlib
import inspect
import json
import runpy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from vllm.v1.worker.gpu import pp_utils
import inference_31b_mtp4_lanes12_cpu_feedback as candidate
from inference_31b_mtp4_lanes12_cpu_feedback import TwelveLaneCPUFeedbackHandler as Handler


def run():
    assert candidate.screened.model_runner.PPHandler is Handler
    old = ast.parse(inspect.getsource(candidate.screened.MTP4CPUFeedbackHandler))
    new = ast.parse(inspect.getsource(Handler))
    old_init, new_init = old.body[0].body[0], new.body[0].body[0]
    class Restore(ast.NodeTransformer):
        def visit_Attribute(self,node):
            node=self.generic_visit(node)
            if isinstance(node.value,ast.Name) and node.value.id == 'screened':
                assert node.attr == 'PPHandler'
                return ast.Name(id='PPHandler',ctx=ast.Load())
            return node
    new_init=ast.fix_missing_locations(Restore().visit(new_init))
    # Restore just the changed capacity guard and message before comparing ASTs.
    new_text = ast.unparse(new_init).replace('max_num_reqs != 12','max_num_reqs != 6').replace(
        'Require PP6/maxseq12/four-draft feedback','Require original PP6/maxseq6/four-draft feedback')
    old_text = ast.unparse(old_init)
    assert ast.dump(ast.parse(new_text)) == ast.dump(ast.parse(old_text))
    initialized=[]
    def native_init(self,*args):
        initialized.append(args); self.is_last_rank=False
    group=SimpleNamespace(world_size=6,ranks=list(range(6)))
    with patch.object(candidate,'get_pp_group',lambda:group), patch.object(candidate.screened.PPHandler,'__init__',native_init), patch.object(torch.distributed,'new_group',lambda **kw:kw):
        h=Handler(12,4,torch.device('cpu'))
        assert initialized==[(12,4,torch.device('cpu'))]
        for args in ((6,4),(13,4),(12,0),(12,3)):
            try:Handler(*args,torch.device('cpu'))
            except ValueError:pass
            else:raise AssertionError('Unsupported feedback geometry accepted')
    cases=[]
    variants=[([11],[0],[True]),([2,11],[0,0],[True,True]),
        ([2,11],[1,0],[True,True]),([2,11],[1,1],[True,True]),
        ([2,11],[0,0],[False,True]),(list(reversed(range(12))),[0]*12,[True]*12),
        (list(reversed(range(12))),[i%2 for i in range(12)],[i%3!=0 for i in range(12)])]
    for indices,freed,needed in variants:
        events=[]; n=len(indices)
        class Event:
            def record(self,stream): events.append('record')
            def synchronize(self): events.append('DMA_complete')
        class Work:
            def __init__(self,name): self.name=name
            def wait(self): events.append('wait_'+self.name)
        h=Handler.__new__(Handler); h.device=torch.device('cpu')
        h.broadcast_stream=SimpleNamespace(synchronize=lambda:None)
        def wait_event(event):
            assert events[-1]=='DMA_complete'; events.append('native_wait')
        h.main_stream=SimpleNamespace(wait_event=wait_event)
        h.req_idx_gen_np=np.zeros(12,dtype=np.int32); h.req_idx_gen_np[indices]=freed
        h.feedback_counts=dict(cpu_consumed=0,cpu_drafts_consumed=0)
        tokens=torch.empty((n,5),dtype=torch.int64); counts=torch.empty((2,n),dtype=torch.int32)
        drafts=torch.empty((n,4),dtype=torch.int64)
        mapping=np.array(indices,dtype=np.int32)
        slot=pp_utils.PendingRecv(Event(),tokens,*counts.unbind(0),torch.as_tensor(mapping),mapping,
            np.array(needed),np.zeros(n,dtype=np.int32),drafts)
        host_tokens=torch.arange(n*5).reshape(n,5)+10
        host_counts=torch.stack((torch.full((n,),5,dtype=torch.int32),torch.zeros(n,dtype=torch.int32)))
        host_drafts=torch.arange(n*4).reshape(n,4)+100
        works=[Work('tokens'),Work('counts'),Work('drafts')]
        h.cpu_pending={id(slot):(works,host_tokens,host_counts,counts)}
        h.cpu_draft_pending={id(slot):(host_drafts,works[-1])}
        h.queue=deque([slot]+[None]*5)
        destination=torch.full((12,4),-1,dtype=torch.int64)
        with patch.object(torch.cuda,'stream',lambda stream:nullcontext()),patch.object(pp_utils,'async_tensor_h2d',lambda data,**kw:torch.as_tensor(data)):
            output=h.get_prev_sampled_outputs(destination)
        assert events[:6]==['wait_drafts','wait_tokens','wait_counts','wait_drafts','record','DMA_complete']
        assert torch.equal(tokens,host_tokens) and torch.equal(counts,host_counts) and torch.equal(drafts,host_drafts)
        assert not h.cpu_pending and not h.cpu_draft_pending and len(h.queue)==6 and h.queue[-1] is None
        expected=torch.full((12,4),-1,dtype=torch.int64)
        excluded=np.array(freed,dtype=bool)|~np.array(needed)
        for i,idx in enumerate(indices):
            if not excluded[i]: expected[idx]=host_drafts[i]
        assert torch.equal(destination,expected)
        if excluded.all(): assert output is None
        else: assert output['idx_mapping'].tolist()==np.where(excluded,-1,indices).tolist()
        cases.append(dict(indices=indices,freed=freed,needed=needed,all_three_buffers_exact=True,native_draft_update_exact=True))
    # Reuse unchanged sender/error/inference-mode drain checks with this subclass.
    original=runpy.run_path('/base_probe.py')
    original['run'].__globals__['Handler']=Handler
    inherited=original['run']()
    assert not torch.cuda.is_initialized()
    return dict(CPU_only=True,GPU_devices=0,model_startups=0,constructor_only_capacity_guard_change=True,
        native_constructor_received12=True,unsupported_geometries_rejected=4,native_consumer_cases=cases,
        inherited_transport=inherited,native_consumer_sha256=hashlib.sha256(inspect.getsource(candidate.screened.PPHandler.get_prev_sampled_outputs).encode()).hexdigest(),
        scope='Actual native consumer with CPU tensors/fake CUDA events/collectives; no real distributed or GPU protocol, model quality or speed proof.')


if __name__=='__main__': print(json.dumps(run()))
