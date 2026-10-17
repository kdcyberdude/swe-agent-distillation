from benchmarks.training_perf.inference_mirage_adk_worker import matches


def test_only_declared_original_bf16_modules_match():
    assert matches('e2b_mlp','model.layers.15.mlp.down_proj',(1536,12288))
    assert matches('31b_head_tp2','lm_head',(131072,5376))
    assert matches('qwen_mtp_fc','model.fc',(5120,10240))
    assert not matches('qwen_mtp_fc','model.layers.0.self_attn.q_proj',(5120,10240))
    assert not matches('31b_head_tp2','model.layers.0.mlp.down_proj',(131072,5376))
    assert not matches('e2b_mlp','model.layers.0.per_layer_projection',(1536,256))


def test_dynamic_export_keeps_runtime_b1_dispatch():
    import torch
    from benchmarks.training_perf.inference_mirage_adk_worker import MirageMethod,mirage_linear,_STATES

    # Export a larger token example with one dynamic graph accepting B1. vLLM
    # reuses such a graph without retracing Python shape branches at decode.
    mirage_linear.register_kernel('cpu',mirage_linear._init_fn)
    seen=[]
    class Native:
        def apply(self,layer,x,bias=None):
            seen.append(('native',x.shape[0]))
            return torch.nn.functional.linear(x,layer.weight,bias)
    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight=torch.nn.Parameter(torch.arange(32,dtype=torch.bfloat16).reshape(8,4)/32,requires_grad=False)
            self.register_buffer('last',torch.zeros(1,4,dtype=torch.bfloat16))
            self.method=MirageMethod(Native(),'dynamic_test',self.last)
        def forward(self,x):return self.method.apply(self,x)
    layer=Layer()
    def projection(x,weight,last):
        seen.append(('mirage',x.shape[0]));last.copy_(x)
        return torch.nn.functional.linear(x,weight)
    _STATES['dynamic_test']=dict(projection=projection,native=layer.method.native,layer=layer)
    try:
        x=torch.arange(16,dtype=torch.bfloat16).reshape(4,4)/16
        with torch.inference_mode():
            exported=torch.export.export(layer,(x,),dynamic_shapes={'x':{0:torch.export.Dim('tokens',min=1,max=8)}})
            assert any(n.target==torch.ops.adk_mirage.linear.default for n in exported.graph.nodes)
            graph=exported.module()
            assert torch.equal(graph(x),torch.nn.functional.linear(x,layer.weight))
            small=x[:1].clone()
            assert torch.equal(graph(small),torch.nn.functional.linear(small,layer.weight))
            assert seen==[('native',4),('mirage',1)]
            assert torch.equal(layer.last,small)
    finally:
        _STATES.pop('dynamic_test')
