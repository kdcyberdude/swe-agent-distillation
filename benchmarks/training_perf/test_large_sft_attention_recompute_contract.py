"""CPU dependency proof using the actual attention and frozen autograd classes.

Toy operands prove only the substitution contract. They do not qualify a GPU
cache, a model update, numerical accuracy or memory/performance behavior.
"""
from types import SimpleNamespace

from benchmarks.training_perf import large_sft_run as base


def test_cached_frozen_O_output_allows_placeholder_attention_Y_without_changing_VJP(monkeypatch):
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(7)
    flags = torch.backends.cuda.matmul
    for name in ['allow_tf32','allow_bf16_reduced_precision_reduction','allow_fp16_reduced_precision_reduction']:
        monkeypatch.setattr(flags,name,False)
    original_deterministic = torch.are_deterministic_algorithms_enabled()
    original_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    retained = __import__('baseline32k-large-SFT600-observer-query600-worker-v1')
    binding = retained.native.run.__globals__['attention_binding']
    owner_module = base.load(base.RESEARCH/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py',
        'cache_dependency_owner_CPU')
    class Registry(dict):
        def register(self,name,operation):self[name] = operation
    class Mask:
        length,window = 13,None
    native = SimpleNamespace(NAME='toy-native',tiled_attention_forward=lambda *args:None,TrainingMask=Mask)
    module = SimpleNamespace(sliding_window=None,is_causal=True,num_key_value_groups=1)
    inputs = [torch.randn(1,1,13,8,dtype=torch.bfloat16) for _ in range(3)]
    weight = torch.randn(4,8,dtype=torch.bfloat16)
    incoming = torch.randn(1,13,4,dtype=torch.bfloat16)
    def attention(q,k,v):
        logits = q.float()@k.float().transpose(-1,-2)
        mask = torch.ones(13,13,dtype=torch.bool).tril()
        probability = logits.masked_fill(~mask,-float('inf')).softmax(-1)
        return (probability@v.float()).to(torch.bfloat16).permute(0,2,1,3).contiguous()
    cached = torch.nn.functional.linear(attention(*inputs).reshape(1,13,8),weight)
    results = []
    try:
        for replay in [False,True]:
            services = dict(attention=0,projection=0,placeholder_seen=False)
            def forward(q,k,v,window):
                if replay:return torch.zeros(1,13,1,8,dtype=q.dtype)
                services['attention'] += 1
                return attention(q,k,v)
            def vjp(q,k,v,go,window):
                with torch.enable_grad():
                    leaves = [x.detach().requires_grad_() for x in (q,k,v)]
                    return torch.autograd.grad(attention(*leaves),leaves,go)
            provider = SimpleNamespace(LENGTHS=(13,),create=lambda *args,**kwargs:SimpleNamespace(forward=forward,vjp=vjp))
            def projection(value,spec):
                if replay:
                    services['placeholder_seen'] = bool(value.count_nonzero()==0)
                    return cached.clone()
                services['projection'] += 1
                return torch.nn.functional.linear(value,weight)
            owner = SimpleNamespace(torch=torch,native=SimpleNamespace(_native_forward=projection),
                validate=lambda spec:None,generation=7,device=torch.device('cpu'),
                raw=lambda *args:(None,None),decode_weight=lambda *args:weight)
            frozen = owner_module.owner_function(owner)
            registry = Registry({native.NAME:native.tiled_attention_forward})
            leaves = [x.detach().clone().requires_grad_() for x in inputs]
            with binding(torch,native,registry,provider) as (_,calls):
                y,_ = registry[native.NAME](module,*leaves,Mask(),scaling=1.0)
                output = frozen.apply(y.reshape(1,13,8),dict(stem='toy.o_proj',shape=(4,8)))
                gradients = torch.autograd.grad(output,leaves,incoming)
            assert calls['forward']['global'] == calls['backward']['global'] == 1
            assert services['attention'] == services['projection'] == int(not replay)
            assert services['placeholder_seen'] == replay
            results.append((output.detach(),gradients))
        for control,actual in zip((results[0][0],*results[0][1]),(results[1][0],*results[1][1])):
            assert torch.equal(control.view(torch.int16),actual.view(torch.int16))
    finally:torch.use_deterministic_algorithms(original_deterministic,warn_only=original_warn)
