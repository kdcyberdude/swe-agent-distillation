"""Bounded frozen replay with fused conversion epilogues and explicit native-order input VJP."""
from contextlib import contextmanager
import importlib.util,inspect,textwrap
from pathlib import Path
HERE=Path(__file__).resolve().parent

def load(path,name):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

@contextmanager
def binding(torch,gemma,*,enabled=False):
    assert enabled is True
    fast=load(HERE/'small_sft50_half_epilogues_scale.py','sft50_epilogue_mm')
    parent=load(HERE.parent/'small_sft_mlp_replay.py','sft50_epilogue_parent')
    source=textwrap.dedent(inspect.getsource(parent.make_forward))
    start=source.index('                with torch.enable_grad():',source.index('        def backward(ctx, incoming):'))
    end=source.index('            return torch.cat(gradients, dim=1), None',start)
    after='''                gradients.append(_input_vjp(torch,part,gradient,ctx.module.gate_proj.weight,
                                             ctx.module.up_proj.weight,ctx.module.down_proj.weight))
'''
    namespace={**vars(parent),'_input_vjp':fast.input_vjp}
    exec(compile(source[:start]+after+source[end:],__file__+':parent','exec'),namespace)
    parent.make_forward=namespace['make_forward']
    # The original useful Linear hooks observe the same three model products.
    # These transient graphs are detached by Frozen.forward; its explicit VJP
    # owns backward. Raise if a transient graph is ever used independently.
    class Product(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,w):return fast.product(torch,x,w)
        @staticmethod
        def backward(ctx,*args):raise RuntimeError('Frozen explicit MLP VJP required')
    class Middle(torch.autograd.Function):
        @staticmethod
        def forward(ctx,g,u):return fast.middle(torch,g,u)
        @staticmethod
        def backward(ctx,*args):raise RuntimeError('Frozen explicit MLP VJP required')
    class Finish(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x):return fast.finish(torch,x)
        @staticmethod
        def backward(ctx,*args):raise RuntimeError('Frozen explicit MLP VJP required')
    replacements=[];original_mlp=gemma.Gemma4TextMLP.forward
    gemma.Gemma4TextMLP.forward=lambda module,x:Finish.apply(module.down_proj(Middle.apply(module.gate_proj(x),module.up_proj(x))))
    try:
        with parent.binding(torch,gemma,enabled=True) as state:
            parent_enable=gemma.Gemma4TextModel.gradient_checkpointing_enable
            def enable(text,*args,**kwargs):
                result=parent_enable(text,*args,**kwargs)
                for layer in text.layers:
                    for module in (layer.mlp.gate_proj,layer.mlp.up_proj,layer.mlp.down_proj):
                        assert not module.weight.requires_grad and module.bias is None
                        replacements.append((module,module.forward,'forward' in module.__dict__))
                        module.forward=lambda x,module=module:Product.apply(x,module.weight)
                return result
            gemma.Gemma4TextModel.gradient_checkpointing_enable=enable
            try:yield state
            finally:
                gemma.Gemma4TextModel.gradient_checkpointing_enable=parent_enable
                for module,original,owned in reversed(replacements):
                    if owned:module.forward=original
                    else:del module.forward
    finally:gemma.Gemma4TextMLP.forward=original_mlp
