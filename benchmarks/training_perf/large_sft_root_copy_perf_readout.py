"""Same stage speed/gradient policy, with copy-stream allocation required."""
import argparse
import json
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_root_anchor_perf_readout as parent
except ImportError:
    import large_sft_root_anchor_perf_readout as parent


def source():
    original=parent.source()
    before="binding['H2D_allocation_stream']=='compute' and binding['copy_waits_for_previous_compute_uses']"
    after="binding['H2D_allocation_stream']=='copy' and not binding['copy_waits_for_previous_compute_uses']"
    assert original.count(before)==1
    changed=original.replace(before,after,1);assert changed.replace(after,before,1)==original
    return changed


scope={**parent.operation.__globals__,'__file__':__file__,'__doc__':__doc__}
exec(compile(source(),__file__+':same_unhashed_memory_and_gradient_audit_copy_stream','exec'),scope)
readout=FunctionType(parent.readout.__code__,{**vars(parent),'operation':scope['readout'],
    '__file__':__file__,'__doc__':__doc__},'readout')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report=readout(args.job_directory)
    with args.output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
