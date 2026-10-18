"""Operation-only128x64 variant: reuse each decoded tile across twice the rows.

Keep reduction64 and the original represented BF16 weights/FP32 dot. Half as
many K-columns are decoded per CTA; incoming-row traffic grows. This changes
the measured cost hypothesis, not its numerical policy or model admission.
"""
import linecache
from pathlib import Path
from types import ModuleType

try:
    from . import large_sft_marlin_fused_vjp as parent
except ImportError:
    import large_sft_marlin_fused_vjp as parent

LOWERINGS=[
    ('groups=KBASE//32+tl.arange(0,4)','groups=KBASE//32+tl.arange(0,2)'),
    ('tl.reshape(bits,(4,2,2,2,2,2,2,2,2,2,2,2))','tl.reshape(bits,(2,2,2,2,2,2,2,2,2,2,2,2))'),
    ('(4,64,32))-8','(2,64,32))-8'),
    ('return tl.reshape(tl.permute(weight,(1,0,2)),(64,128))','return tl.reshape(tl.permute(weight,(1,0,2)),(64,64))'),
    ('rows=tl.program_id(0)*64+tl.arange(0,64)','rows=tl.program_id(0)*128+tl.arange(0,128)'),
    ('columns=tl.program_id(1)*128+tl.arange(0,128)','columns=tl.program_id(1)*64+tl.arange(0,64)'),
    ('accumulator=tl.zeros((64,128),tl.float32)','accumulator=tl.zeros((128,64),tl.float32)'),
    ('tl.program_id(1)*128,GROUP_N)','tl.program_id(1)*64,GROUP_N)'),
    ('_matmul[(triton.cdiv(rows,64),k//128)]','_matmul[(triton.cdiv(rows,128),k//64)]'),
    ('num_warps=4,num_stages=2','num_warps=8,num_stages=2'),
]


def source():
    original=Path(parent.__file__).read_text();changed=original
    for before,after in LOWERINGS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(LOWERINGS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


filename=__file__+':same_BF16_VJP_with128x64_reuse'
text=source();linecache.cache[filename]=(len(text),None,text.splitlines(True),filename)
module=ModuleType('large_sft_fused_VJP_reuse128x64');module.__file__=filename
exec(compile(text,filename,'exec'),module.__dict__)
TILE_AXES=module.TILE_AXES
_weight_tile=module._weight_tile
_matmul=module._matmul
matmul=module.matmul
