"""Batch local QK/packing while keeping each native two-dimensional PV GEMM."""
from types import FunctionType

try:
    from . import large_sft_local_batched_forward as parent
except ImportError:
    import large_sft_local_batched_forward as parent

current = parent.current
LENGTHS = parent.LENGTHS
BEFORE = '        return mm(high, value) + mm(low, value)\n'
AFTER = '''        return torch.stack([torch.mm(high[index],value[index],out_dtype=torch.float32)
            + torch.mm(low[index],value[index],out_dtype=torch.float32)
            for index in range(high.shape[0])])
'''


def source():
    original = parent.source()
    assert original.count(BEFORE) == 1
    changed = original.replace(BEFORE,AFTER)
    assert changed.replace(AFTER,BEFORE) == original
    return changed


create = FunctionType(parent.create.__code__,{**vars(parent),'source':source},'create')
