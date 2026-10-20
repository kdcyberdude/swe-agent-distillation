"""Original bounded common600 controller for the expanded exact-storage worker.

Requires a closed above50 pilot and a separate explicit cost admission. No
collector, owner, counter-integrity, resource or stopping gate is relaxed.
"""
import argparse
from pathlib import Path
from types import FunctionType
try:
    from . import large_sft_fresh_async_sustained_run as parent
    from . import large_sft_fresh_decode_expand_long_worker as worker
except ImportError:
    import large_sft_fresh_async_sustained_run as parent
    import large_sft_fresh_decode_expand_long_worker as worker

base=parent.base;reference=worker.pilot.reference;measurement=parent.measurement
COST=parent.COST;METADATA=parent.METADATA;CHANGED=parent.CHANGED
validate_plan=FunctionType(parent.validate_plan.__code__,{**parent.validate_plan.__globals__,
    'validate_pilot':worker.pilot.validate_plan,'reference':reference},'validate_plan')
controller=FunctionType(parent.controller.__code__,{**parent.controller.__globals__,
    'validate_plan':validate_plan,'ENTRY':Path(__file__).absolute()},'controller')
cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'worker':worker,'validate_plan':validate_plan,
    'controller':controller,'cleanup_ranks':cleanup_ranks,'__doc__':__doc__},'main')


if __name__=='__main__':main()
