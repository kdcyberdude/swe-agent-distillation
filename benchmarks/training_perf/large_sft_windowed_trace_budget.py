"""Same windowed trace and164GiB trainer bound, with a2GiB raw artifact cap.

Retained CUDA runtime/driver/flow records alone exceed512MiB. This changes
only the export-size guard; the tested collector and GPU work stay identical.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys
from types import FunctionType

try:
    from . import large_sft_windowed_transport_profile as parent
except ImportError:
    import large_sft_windowed_transport_profile as parent

base=parent.base
TRACE_LIMIT=2*2**30


@contextmanager
def artifact_budget():
    previous=parent.parent.TRACE_LIMIT;parent.parent.TRACE_LIMIT=TRACE_LIMIT
    try:yield
    finally:parent.parent.TRACE_LIMIT=previous


def validate_plan(plan):
    assert Path(plan['artifact_directory']).name==plan['job_label'],'Trace artifacts require a per-run directory named after the job'
    with artifact_budget():return parent.validate_plan(plan)


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
_main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


def main():
    with artifact_budget():return _main()


def readout(directory):
    with artifact_budget():report=parent.readout(directory)
    return {**report,'scope':__doc__,'transport_trace_artifact_budget_bytes':TRACE_LIMIT}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
