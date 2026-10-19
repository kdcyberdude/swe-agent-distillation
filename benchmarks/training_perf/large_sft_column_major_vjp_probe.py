"""Screen frozen MLP weight memory layout without changing represented values.

Retain original row geometry and precision. Transpose storage once, expose the
same logical BF16 matrix, then compare every VJP bit, FP64 error and timing.
Repeated captured rows remain an explicitly labeled geometry proxy.
"""
import argparse
import inspect
from pathlib import Path

try:
    from . import large_sft_native_lt_rows_probe as parent
except ImportError:
    import large_sft_native_lt_rows_probe as parent

base = parent.parent.base
CACHE = {}


def identity(value):
    return (value.data_ptr(),value._version,tuple(value.shape),tuple(value.stride()),value.dtype,str(value.device))


def matmul(torch,incoming,weight):
    key = id(weight)
    if key not in CACHE:
        column = weight.T.contiguous().T
        CACHE[key] = weight,identity(weight),column
    original,stamp,column = CACHE[key]
    assert original is weight and identity(weight) == stamp, 'Frozen MLP weight changed'
    return incoming@column


def run(plan,output):
    original = inspect.getsource(parent.parent.run)
    changed = original
    seams = [(before,after.replace('_lt_matmul','_column_matmul').replace('cublaslt','column_major'))
        for before,after in parent.SEAMS]
    for before,after in seams:
        assert changed.count(before) == 1
        changed = changed.replace(before,after)
    inverse = changed
    for before,after in reversed(seams):inverse = inverse.replace(after,before)
    assert inverse == original, 'Only candidate layout, comparisons and timing change'
    namespace = {**vars(parent.parent),'_column_matmul':matmul,'__doc__':__doc__}
    exec(compile(changed,__file__+':column_storage_inverse','exec'),namespace)
    try:return namespace['run'](plan,output)
    finally:CACHE.clear()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(base.read(args.plan),args.output)
