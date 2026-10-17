import pytest
import torch

from benchmarks.training_perf import inference_qat_full_input as candidate
from benchmarks.training_perf.inference_qat_probe import references


def test_preserves_complete_contraction_and_native_column_loader(monkeypatch):
    calls=[]
    def initialize(self,input_size,output_size,**kwargs):
        self.input_size=input_size;self.tp_size=2;calls.append(kwargs)
    monkeypatch.setattr(candidate.ColumnParallelLinear,'__init__',initialize)
    monkeypatch.setattr(candidate.ColumnParallelLinear,'forward',lambda self,x:(x,None))
    halves=[torch.full((2,4096),i,dtype=torch.bfloat16) for i in (1,2)]
    monkeypatch.setattr(candidate,'tensor_model_parallel_all_gather',lambda x:torch.cat(halves,dim=-1))
    layer=candidate.FullInputParallelLinear(8192,5376,bias=False,quant_config=object(),
        prefix='model.layers.0.self_attn.o_proj')
    result,bias=layer.forward(halves[0])
    assert bias is None and torch.equal(result,torch.cat(halves,dim=-1))
    assert calls[0]['gather_output'] and not calls[0]['bias'] and calls[0]['return_bias']
    with pytest.raises(ValueError,match='complete original BF16'):layer.forward(halves[0].float())


def test_rejects_unsupported_projection_and_parallel_contracts(monkeypatch):
    monkeypatch.setattr(candidate.ColumnParallelLinear,'__init__',lambda self,*a,**k:setattr(self,'tp_size',1))
    base=dict(input_size=8192,output_size=5376,bias=False,quant_config=object(),prefix='model.layers.0.self_attn.o_proj')
    for change in [dict(bias=True),dict(reduce_results=False),dict(input_is_parallel=False),
                   dict(disable_tp=True),dict(quant_config=None),dict(params_dtype=torch.float16),
                   dict(output_size=4096),dict(input_size=4096),dict(prefix='other')]:
        with pytest.raises(ValueError,match='eligible'):candidate.FullInputParallelLinear(**(base|change))
    with pytest.raises(ValueError,match='two-way'):candidate.FullInputParallelLinear(**base)


def test_original_group32_packed_values_and_scales_follow_output_rows():
    # Real signed-int4 packing convention, distinct scale for every group/row.
    packed=torch.tensor([[0x76543210,0xFEDCBA98-2**32]*4 for _ in range(4)],dtype=torch.int32)
    scales=torch.tensor([[.5,1.],[1.5,2.],[2.5,3.],[3.5,4.]],dtype=torch.bfloat16)
    x=torch.arange(1,65,dtype=torch.bfloat16).reshape(1,-1)
    exact,rounded=references(x,packed,scales)
    shards=[references(x,p,s) for p,s in zip(packed.chunk(2),scales.chunk(2),strict=True)]
    torch.testing.assert_close(torch.cat([r[0] for r in shards],dim=-1),exact,atol=0,rtol=0)
    torch.testing.assert_close(torch.cat([r[1] for r in shards],dim=-1),rounded,atol=0,rtol=0)
    expected=(x.double()*torch.tensor(list(range(-8,8))*4).double()*scales[2].double().repeat_interleave(32)).sum()
    assert exact[0,2]==expected


def test_partial_dot_bf16_rounding_can_change_a_complete_dot():
    # Diagnostic only: this demonstrates a possible mechanism, not its presence
    # in the retained full-model failures or the correctness of a GPU kernel.
    x=torch.tensor([[1.,1.,1.,1.]],dtype=torch.bfloat16)
    w=torch.tensor([[256.,1.,-256.,1.]],dtype=torch.bfloat16)
    full=(x.float()@w.float().T).to(torch.bfloat16)
    partials=[(a.float()@b.float().T).to(torch.bfloat16) for a,b in zip(x.chunk(2,dim=1),w.chunk(2,dim=1),strict=True)]
    reduced=(partials[0]+partials[1]).to(torch.bfloat16)
    assert full.item()==2. and reduced.item()!=full.item()
