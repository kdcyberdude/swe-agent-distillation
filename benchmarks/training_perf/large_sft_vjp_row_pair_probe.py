"""Compare native larger-row VJPs with the original separate1024-row calls.

All represented operands, precision flags and useful rows stay fixed. Require
explicit byte evidence before proposing paired-row backward integration.
"""
import argparse
import inspect
from pathlib import Path

try:
    from . import large_sft_native_lt_rows_probe as parent
except ImportError:
    import large_sft_native_lt_rows_probe as parent

base = parent.parent.base


def native_tiles(torch,incoming,weight):
    return torch.cat([part@weight for part in incoming.split(1024)],dim=0)


def full_rows(torch,incoming,weight):return incoming@weight


def source():
    original = inspect.getsource(parent.parent.run)
    seams = []
    for before,after in parent.SEAMS:
        changed = after.replace('_lt_matmul','_full_rows').replace('cublaslt','full_rows')
        changed = changed.replace('native = incoming@weight','native = _native_tiles(torch,incoming,weight)')
        changed = changed.replace('timing = parent.timed(torch, lambda: incoming@weight)',
            'timing = parent.timed(torch, lambda: _native_tiles(torch,incoming,weight))')
        seams.append((before,changed))
    changed = original
    for before,after in seams:
        assert changed.count(before) == 1
        changed = changed.replace(before,after)
    inverse = changed
    for before,after in reversed(seams):inverse = inverse.replace(after,before)
    assert inverse == original
    return changed


def run(plan,output):
    namespace = {**vars(parent.parent),'_native_tiles':native_tiles,'_full_rows':full_rows,'__doc__':__doc__}
    exec(compile(source(),__file__+':native_rows_inverse','exec'),namespace)
    return namespace['run'](plan,output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(base.read(args.plan),args.output)
