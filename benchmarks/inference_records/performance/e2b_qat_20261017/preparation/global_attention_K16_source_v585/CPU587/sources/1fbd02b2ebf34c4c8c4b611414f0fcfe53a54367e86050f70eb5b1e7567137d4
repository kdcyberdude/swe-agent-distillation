"""Reuse the GPU-hidden compiler gate for one full-value M64/K16 hypothesis."""
import argparse
import inspect
from pathlib import Path
from types import FunctionType

import inference_adk_qat_global_vo_compile as original


def functions():
    source = inspect.getsource(original.worker)
    changes = [('M64_K16_V256', 'M64_K16_V512'),
               ("assert grid[-1] == (2 if label == 'M64_K16_V512' else 1)",
                'assert len(grid) == 2 and grid[-1] == 1')]
    modified = source
    for old,new in changes:
        assert old in modified
        modified = modified.replace(old,new)
    inverse = modified
    for old,new in reversed(changes):
        assert new in inverse
        inverse = inverse.replace(new,old)
    assert inverse == source
    namespace = dict(original.__dict__, __file__=__file__)
    exec(compile(modified, '<unchanged-offline-gate-full-value-K16>', 'exec'), namespace)
    return namespace['worker'], FunctionType(original.run.__code__, namespace)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    worker,run = functions()
    worker(args.output) if args.worker else run(args.plan,args.output)
