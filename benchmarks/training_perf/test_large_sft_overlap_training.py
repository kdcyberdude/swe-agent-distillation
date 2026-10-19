from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_overlap_training as m


def test_shared_positions_proves_native_call_order_and_detects_signed_zero():
    lengths=[3,4,5,3,4,5];calls=[]
    def positions(total):
        calls.append(total);value=torch.arange(total,dtype=torch.float32).view(1,total,1)
        return {kind:(value.clone(),value.clone()+1) for kind in (False,True)}
    views,proof=m.shared_positions(torch,positions,lengths)
    assert calls==[5]+lengths*3 and len(proof['native_generation_checks'])==72
    assert proof['physical_bytes']==4*5*4 and proof['all_prefix_bytes_exact']
    assert all(row[False][0].untyped_storage().data_ptr()==views[0][False][0].untyped_storage().data_ptr() for row in views)
    def changed(total):
        row=positions(total)
        if total==3:row[False][0][0,0,0]=-0.
        return row
    with pytest.raises(AssertionError,match='Native RoPE prefixes differ'):m.shared_positions(torch,changed,lengths)


@pytest.mark.parametrize('stage,count',[(0,3),(3,3),(5,2)])
def test_dispatch_runs_six_documents_through_three_updates_and_keeps_original_gradient_sums(monkeypatch,stage,count):
    lengths=(3,4,5,3,4,5);monkeypatch.setattr(m.mixed.memory,'TOTALS',lengths)
    parameter=torch.tensor([2.],dtype=torch.bfloat16);module=object();native=object();seen=[]
    class State:
        def __init__(self,document):
            self.torch=api;self.policy=policy;self.native=native;self.rows=[(parameter,)]
            self.layers=[SimpleNamespace(index=4,module=module,frame=SimpleNamespace(document=document),values=object())]
        @contextmanager
        def binding(self):yield self
        def forward(self,value,start):
            seen.append(('F',self.layers[0].frame.document,start));return value+1
        def begin_backward(self):seen.append(('begin',self.layers[0].frame.document))
        def backward(self,start,value,parameters):
            assert parameters==[parameter];seen.append(('B',self.layers[0].frame.document,start))
            return value+2,torch.full_like(parameter,start+1)
        def finish(self):return dict(document=self.layers[0].frame.document)
        def recycle(self,total,positions,document):
            self.layers[0].frame=SimpleNamespace(document=document);self.layers[0].values=object()
    def embedding(ids):return torch.zeros((*ids.shape,5376),dtype=torch.bfloat16)
    policy=SimpleNamespace(text_model=SimpleNamespace(embed_tokens=embedding,norm=lambda value:value,
        config=SimpleNamespace(final_logit_softcapping=30.)),lm_head=object())
    api=SimpleNamespace(no_grad=torch.no_grad,enable_grad=torch.enable_grad,tensor=torch.tensor,int64=torch.int64,
        bfloat16=torch.bfloat16,empty=torch.empty,arange=torch.arange,autograd=torch.autograd,isfinite=torch.isfinite)
    head_calls=[]
    def selected_logprobs(normalized,head,ids,targets,**options):
        head_calls.append((len(ids),targets.tolist(),options));return -normalized[targets-1,0].float()
    overlap=m.Overlap.__new__(m.Overlap);overlap.torch=api;overlap.policy=policy;overlap.stage=stage
    overlap.case=dict(host_slots=40);overlap.positions=[None]*6;overlap.pools={};overlap.KV_pools={}
    overlap.states=[State(document) for document in range(count)];overlap.repetition=-1
    overlap.timed=lambda phase,document,start,end,operation,*args:operation(*args)
    order=[]
    def forward(document):
        order.extend(dict(phase='F',document=document,start=start,end=min(start+2,lengths[document])) for start in range(0,lengths[document],2))
    if stage==5:
        forward(0)
        for document in range(6):
            blocks=list(reversed(range(0,lengths[document],2)))
            order.append(dict(phase='B',document=document,start=blocks[0],end=lengths[document]))
            if document+1<6:order.append(dict(phase='F',document=document+1,start=0,end=2))
            order.extend(dict(phase='B',document=document,start=start,end=min(start+2,lengths[document])) for start in blocks[1:])
            if document+1<6:
                order.extend(dict(phase='F',document=document+1,start=start,end=min(start+2,lengths[document+1])) for start in range(2,lengths[document+1],2))
    else:
        for document in range(count):forward(document)
        for document in range(6):
            order.extend(dict(phase='B',document=document,start=start,end=min(start+2,lengths[document])) for start in reversed(range(0,lengths[document],2)))
            if document+count<6:forward(document+count)
    def execute(compute):
        for row in order:
            incoming=None if (stage==0 and row['phase']=='F') or (stage==5 and row['phase']=='B') else torch.zeros((1,row['end']-row['start'],5376),dtype=torch.bfloat16)
            result=compute(row,incoming)
            assert (result is None)==((stage==5 and row['phase']=='F') or (stage==0 and row['phase']=='B'))
        return dict(all_logical_owners_closed=True)
    overlap.runtime=SimpleNamespace(device=torch.device('cpu'),execute=execute)
    slots=[dict(parameter=torch.full_like(parameter,99)) for _ in range(6)];report={}
    scope=dict(lengths=list(lengths),examples=[dict(input_ids=[1]*n,loss_start=1) for n in lengths],
        local_rows=[('parameter',parameter,4)],slots=slots,report=report,old=SimpleNamespace(resum=SimpleNamespace(selected_logprobs=selected_logprobs)))
    for repetition in range(3):
        closed,losses=overlap.execute({**scope,'repetition':repetition})
        assert [row['document'] for row in closed]==list(range(6))
        assert all(float(row['parameter'])==sum(start+1 for start in range(0,n,2)) for row,n in zip(slots,lengths))
        assert len(losses)==(6 if stage==5 else 0)
        if stage==5:assert losses==pytest.approx([(n-1)/2027 for n in lengths])
    assert len(report['overlap_lifetimes'])==3
    assert [(row[1],row[2]) for row in seen if row[0]=='B']==[(d,s) for _ in range(3) for d,n in enumerate(lengths) for s in reversed(range(0,n,2))]
    if stage==5:
        assert len(head_calls)==18 and all(options==dict(chunk_size=128,softcap=30.) for _,_,options in head_calls)
