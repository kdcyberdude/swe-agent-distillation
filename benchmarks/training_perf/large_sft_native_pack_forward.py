"""Native matmul/softmax forward with separate-rounding fused probability pack.

Only pointwise packing and a private logits allocation change. Full BF16 output
identity on retained actual inputs is required before a model diagnostic.
"""
import ast
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace

try:
    from . import large_sft_joined_pack_attention as packed
except ImportError:
    import large_sft_joined_pack_attention as packed

HERE = Path(__file__).resolve().parent
NATIVE = HERE / 'research/baseline32k-large-natural-attention-v1.py'
LENGTHS = packed.LENGTHS
SEAMS = (
    ('        high = a.to(torch.bfloat16)\n        low = (a-high.float()).to(torch.bfloat16)\n',
     '        high,low = _probability_pack(torch,a)\n'),
    ('        p = logits.masked_fill(~mask,-float("inf")).softmax(dim=-1)\n',
     '        p = logits.masked_fill_(~mask,-float("inf")).softmax(dim=-1)\n'),
    ('q.shape[2] not in '+repr(LENGTHS),
     'q.shape[2] not in '+repr((1,13,129,*LENGTHS))),
)


def transform(source):
    original = source
    for before,after in SEAMS:
        if source.count(before)!=1 or after in source:
            raise ValueError('Exact native forward packing/mask/semantic-length seam required')
        source=source.replace(before,after,1)
    inverse=source
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    if inverse!=original:raise ValueError('Whole native forward inverse failed')
    ast.parse(source)
    return source


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit native-pack forward admission required')
    spec=importlib.util.spec_from_file_location('native_pack_upstream',NATIVE)
    provider=importlib.util.module_from_spec(spec);spec.loader.exec_module(provider)
    core,pointwise,binding=provider.sources()
    namespace={};exec(compile(pointwise,str(__file__)+':pointwise','exec'),namespace)
    module=ModuleType('native_pack_forward_core')
    module.__dict__.update(_probability_pack=packed.probability_pack,
        _fused_pack=namespace['_pointwise'](torch,binding._bind_kernel()))
    exec(compile(transform(core),str(__file__)+':core','exec'),module.__dict__)
    backend=binding._load('fill').create(torch,module.create(torch,enabled=True),enabled=True)
    return SimpleNamespace(forward=backend.forward,flags=backend.flags,validate=backend.validate,
        ledger=backend.ledger,forward_only=True,numerical_qualified=False)
