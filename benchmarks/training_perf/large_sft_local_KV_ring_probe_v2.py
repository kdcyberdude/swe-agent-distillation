"""Correct the ring probe's local name collision with its reporting module.

Rename only the local beginning of the final KV window. Keep all original
native arithmetic, represented operands, byte gates, ownership and bounds.
Original queued/imported source and both failed first-report attempts remain.
"""
import argparse
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_local_KV_ring_probe as parent
except ImportError:
    import large_sft_local_KV_ring_probe as parent


def operation_source():
    return parent.candidate.parent.replace(parent.operation_source(),[
        ('base=max(0,((total-1)//1024)*1024-1024)',
         'ring_start=max(0,((total-1)//1024)*1024-1024)',1),
        ('frame.window(base,total)','frame.window(ring_start,total)',1),
        ('k[:,:,base:]','k[:,:,ring_start:]',1),
        ('v[:,:,base:]','v[:,:,ring_start:]',1),
    ])


run=FunctionType(parent.run.__code__,{**vars(parent),'operation_source':operation_source,
    '__file__':__file__,'__doc__':__doc__},'run')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(parent.parent.base.read(args.plan),args.output)
