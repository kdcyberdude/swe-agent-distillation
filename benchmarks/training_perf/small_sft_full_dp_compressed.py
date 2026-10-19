"""Allocation-only follow-up: losslessly compress the separate full FP32 dP."""
import inspect
from types import ModuleType

import small_sft_full_dp as current


def rewrite_vjp(source):
    return current.replace(current.rewrite_vjp(source), [
        ('dp_workspace=torch.empty((group_heads,2048,length),device=query.device,dtype=torch.float32)',
         "dp_workspace=_compressible_arena.get(torch,'DP',(group_heads,2048,length),torch.float32)"),
    ])


def build(torch, *, column_output=False, arena=None, register=False):
    if arena is None:
        raise ValueError('Owned compressed full-dP arena required')
    factory = ModuleType('compressed_full_dp_factory')
    factory.__dict__.update(vars(current),rewrite_vjp=rewrite_vjp)
    exec(compile(inspect.getsource(current.build),__file__+':factory','exec'),factory.__dict__)
    result = factory.build(torch,column_output=column_output,arena=arena,register=register)
    result.proof.update(full_dp_compressed=True)
    return result
