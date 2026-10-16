"""BF16 frozen-MLP replay with three measured 4090-to-5090 row exchanges."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


@contextmanager
def binding(torch, gemma, *, enabled=False):
    assert enabled is True
    import torch.distributed as dist
    fast=load(HERE/'small_sft_util50_bf16_lean_epilogues.py','peer_bf16_math')
    core=load(HERE/'small_sft_util50_peer_bank.py','peer_transport')
    parent=load(HERE.parent/'small_sft_mlp_replay.py','peer_replay')
    sm89=torch.cuda.get_device_capability()[0]==8
    def chunk(module):
        return (8192 if module.gate_proj.weight.shape[0]==12288 else 2048) if sm89 else 16384
    transport=None
    def peer():
        nonlocal transport
        if transport is None:
            assert dist.is_initialized() and dist.get_world_size()==6
            transport=core.PeerMLP(torch,dist,dist.get_rank(),8192)
        return transport
    def make_forward(torch, original, state):
        def forward_parts(module, inputs):
            parts=[]
            for part in inputs.split(chunk(module),dim=1):
                with torch.enable_grad(),torch.autograd.graph.saved_tensors_hooks(lambda x:x.detach(),lambda x:x):
                    result=original(module,part)
                parts.append(result.detach())
                del result  # Do not retain a transient graph into the next chunk.
            return torch.cat(parts,dim=1)
        def vjp_parts(module, inputs, incoming):
            return torch.cat([fast.input_vjp(torch,x,g,module.gate_proj.weight,module.up_proj.weight,module.down_proj.weight)
                              for x,g in zip(inputs.split(chunk(module),dim=1),incoming.split(chunk(module),dim=1))],dim=1)
        class Frozen(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inputs, module):
                ctx.save_for_backward(inputs);ctx.module=module
                if state['replay']:
                    result=state['outputs'].pop(module)
                    state['bytes']-=result.numel()*result.element_size();state['reused']+=1
                    return result
                result=peer().forward(module,inputs,forward_parts)
                assert module not in state['outputs']
                state['outputs'][module]=result.detach()
                state['bytes']+=result.numel()*result.element_size()
                state['peak_bytes']=max(state['peak_bytes'],state['bytes']);state['saved']+=1
                assert state['bytes']<=state['max_bytes']
                return result
            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx,incoming):
                (inputs,)=ctx.saved_tensors
                return peer().backward(ctx.module,inputs,incoming,vjp_parts),None
        def forward(module,inputs):
            assert inputs.dtype==torch.bfloat16 and not any(p.requires_grad for p in module.parameters())
            return Frozen.apply(inputs,module)
        return forward
    parent.make_forward=make_forward
    original=gemma.Gemma4TextMLP.forward
    gemma.Gemma4TextMLP.forward=lambda module,x:module.down_proj(fast.gate.apply(torch,module.gate_proj(x),module.up_proj(x)))
    try:
        with parent.binding(torch,gemma,enabled=True) as state:
            yield state
            state['peer']=transport.receipt() if transport is not None else None
    finally:gemma.Gemma4TextMLP.forward=original
