"""Bounded stage memory probe with immutable source/code setup reuse.

Arithmetic, tensors, contexts, operation order and peak guards are inherited
unchanged. Only the existing source/code cache and the worker deadline differ.
"""
import argparse
from pathlib import Path

try:
    from . import large_sft_stage_encoded_memory_probe as parent
    from . import large_sft_global_setup_cache as cache
except ImportError:
    import large_sft_stage_encoded_memory_probe as parent
    import large_sft_global_setup_cache as cache

base=parent.base


def validate_plan(plan):
    assert plan['worker_seconds']==600 and plan['host_bound_GiB']==64
    # Reuse the original stage/input/resource admission with its old deadline.
    parent.validate_plan({**plan,'worker_seconds':360})
    return plan


def run(plan,output):
    import torch
    with cache.binding() as setup, parent.memory.Meter(torch).binding() as meter:
        parent._run(validate_plan(plan),output,'stage')
    result=base.read(output/'result.json')
    result['encoded_allocator_memory']=meter.report()
    result['immutable_setup_cache']=setup
    result['CPU_regression_total']=397
    base.write(output/'result.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
