"""Repeat the receive-ahead packet proof under the model's exact allocator.

Retain all packet, delay, request, source and resource gates. Require actual
expandable storage for every persistent input/output buffer, not just an env var.
"""
import argparse
import inspect
import json
import os
from pathlib import Path

try:
    from . import large_sft_overlap_wire_probe as parent
    from . import large_sft_expandable_NCCL_canary as canary
except ImportError:
    import large_sft_overlap_wire_probe as parent
    import large_sft_expandable_NCCL_canary as canary

BEFORE='        stage=compiled[\'gpus\'].index(rank);runtime=transport.Runtime(torch,dist,compiled,stage)\n'
AFTER=BEFORE+'''        assert os.environ['PYTORCH_ALLOC_CONF']==_canary.CONFIG==plan['allocator_configuration']
        buffers=runtime.input_buffers+runtime.output_buffers
        witnesses=[_canary.expandable_storage(torch,value) for value in buffers]
        assert witnesses and all(witnesses)
        report['expandable_wire_buffers']=dict(configuration=_canary.CONFIG,all_actual_buffers_expandable=True,
            input_buffers=len(runtime.input_buffers),output_buffers=len(runtime.output_buffers))
        del buffers,witnesses
'''


def source():
    original=inspect.getsource(parent.run);assert original.count(BEFORE)==1
    changed=original.replace(BEFORE,AFTER,1);assert changed.replace(AFTER,BEFORE,1)==original
    return changed


_scope={**vars(parent),'_canary':canary,'__doc__':__doc__}
exec(compile(source(),__file__+':same_packets_actual_expandable_buffers','exec'),_scope)
run=_scope['run']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.plan.read_text()),args.output)
