"""Original fixed actual-input/semantic FP64 screen for single-BF16 products."""
import argparse
import inspect
import os
from pathlib import Path
import sys

try:
    from . import large_sft_capture_oracle_probe as parent
    from . import large_sft_single_bf16_global as candidate
except ImportError:
    import large_sft_capture_oracle_probe as parent
    import large_sft_single_bf16_global as candidate


def variant_sources(variant):
    assert variant=='single_bf16_global'
    files=[Path(__file__),Path(candidate.__file__),Path(__file__).with_name('test_large_sft_single_bf16_global.py')]
    return Path(candidate.__file__),dict(files={str(path):parent.numeric.sha(path) for path in files},
        candidate_arithmetic=candidate.__doc__)


def source():
    original=inspect.getsource(parent.main)
    before='control=native.create(torch,256,False)';after='control=_current_control(torch)'
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    identity_before='native_source_identities=native.identities()'
    identity_after='native_source_identities=_current_control_sources()'
    assert changed.count(identity_before)==1
    changed=changed.replace(identity_before,identity_after,1)
    assert changed.replace(identity_after,identity_before,1).replace(after,before,1)==original
    return changed


def control_sources():
    files=[Path(candidate.__file__),Path(candidate.current.__file__),Path(candidate.native.__file__)]
    return dict(operation_control='Current native dual-BF16 global products; same factory as candidate',
        files={str(path):parent.numeric.sha(path) for path in files},semantic_native_control=parent.native.identities())


if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--physical-gpu',type=int,choices=(2,5),required=True)
    chosen,remaining=parser.parse_known_args()
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[chosen.physical_gpu]
    sys.argv=[sys.argv[0],*remaining]
    namespace={**vars(parent),'VARIANTS':('single_bf16_global',),'variant_sources':variant_sources,
        '_current_control':candidate.create_control,'_current_control_sources':control_sources}
    exec(compile(source(),__file__+':original_oracle_with_matched_current_control','exec'),namespace)
    namespace['main']()
