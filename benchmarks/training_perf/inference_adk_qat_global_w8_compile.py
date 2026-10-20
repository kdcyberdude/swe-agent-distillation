"""Reuse the GPU-hidden compiler gate for native M32/K32 with eight warps."""
import argparse
import inspect
from pathlib import Path
from types import FunctionType

import inference_adk_qat_global_small_compile as original


def worker_source(source):
    changes=[("'M16_K16_V512'","'M32_W8_V512'"),('(16, 16, 4, 1)','(32, 32, 8, 3)')]
    modified=source
    for before,after in changes:
        if modified.count(before)!=1:
            raise ValueError('Original offline candidate declaration changed')
        modified=modified.replace(before,after)
    inverse=modified
    for before,after in reversed(changes):
        if inverse.count(after)!=1:
            raise ValueError('Ambiguous offline declaration inverse')
        inverse=inverse.replace(after,before)
    if inverse!=source:
        raise ValueError('Undeclared offline worker change')
    return modified


def functions():
    namespace=dict(vars(original),__file__=__file__)
    exec(compile(worker_source(inspect.getsource(original.worker)),
                 '<unchanged-offline-M32-eight-warp-gate>','exec'),namespace)
    return namespace['worker'],FunctionType(original.run.__code__,namespace)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    worker,run=functions()
    worker(args.output) if args.worker else run(args.plan,args.output)
