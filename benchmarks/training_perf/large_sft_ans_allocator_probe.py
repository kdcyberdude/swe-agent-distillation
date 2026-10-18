"""Repeat the byte-plane screen with native allocations owned by Torch.

This measures whether native allocation/free costs explain the previous wall
latency while bringing callback-owned bytes under the existing Torch cap.
Unregistered native workspace still requires a separate memory inventory.
"""
import json
from pathlib import Path
import sys
from types import FunctionType

try:
    from . import large_sft_ans_planes_probe as parent
    from . import large_sft_ans_torch_allocator as allocator
except ImportError:
    import large_sft_ans_planes_probe as parent
    import large_sft_ans_torch_allocator as allocator


def validate(plan):
    parent.validate(plan)
    assert plan['ANS_device_allocator'] == 'torch_current_compute_stream'
    return plan


def run(plan, output):
    import torch
    assert not torch.cuda.is_initialized()
    sys.path.insert(0, plan['codec_directory'])
    from nvidia import nvcomp
    proof = None
    try:
        with allocator.binding(torch, nvcomp, plan['physical_gpus']) as proof:
            parent.run(plan, output)
    finally:
        path = output/'result.json'
        if proof is not None and path.exists():
            report = json.loads(path.read_text())
            report['native_device_allocator'] = dict(proof)
            report['ANS_device_allocator'] = plan['ANS_device_allocator']
            report['scope'] = __doc__
            path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    assert proof['restored'] and proof['allocation_calls'] > 0
    assert proof['live_requested_bytes'] == 0, 'Native codec callback buffers remain live'


original = parent.main
main = FunctionType(original.__code__, {**original.__globals__, 'validate':validate, 'run':run,
    '__file__':__file__, '__doc__':__doc__}, original.__name__, original.__defaults__, original.__closure__)


if __name__ == '__main__':
    main()
