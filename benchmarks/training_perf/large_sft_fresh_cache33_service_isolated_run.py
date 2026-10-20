"""Require an externally provided backend10-off window before common600 starts.

This entrypoint never changes SwarmUI or GPU6. It checks the window again at
actual GPU admission, then uses the exact collector-CPU-isolated controller.
"""
from pathlib import Path
from types import FunctionType
try:
    from . import large_sft_fresh_cache33_sustained_run as parent
    from . import large_sft_GPU6_backend_window as window
except ImportError:
    import large_sft_fresh_cache33_sustained_run as parent
    import large_sft_GPU6_backend_window as window
base=parent.base;worker=parent.worker;reference=parent.reference;COST=parent.COST;validate_plan=parent.validate_plan
QUEUE_CPUs=parent.QUEUE_CPUs;TRAINER_CPUs=parent.TRAINER_CPUs;COLLECTOR_CPUs=parent.COLLECTOR_CPUs
topology=parent.topology;partition=parent.partition
controlled=FunctionType(parent.controller.__code__,{**parent.controller.__globals__,'ENTRY':Path(__file__).absolute()},'controller')


def controller(plan_path,output):
    window.check()
    return controlled(plan_path,output)


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'controller':controller,'cleanup_ranks':cleanup_ranks,'__doc__':__doc__},'main')


if __name__=='__main__':main()
